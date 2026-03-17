# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Copyright (c) Institute of Information Processing, Leibniz University Hannover.

"""
Train and eval functions used in main.py
"""
import math
import sys
import os
import json
import time
from typing import Iterable
import numpy as np

import torch

from dataset.coco_eval import CocoEvaluator
import util.misc as utils
from util.box_ops import rescale_bboxes, box_iou
from lib.evaluation.sg_eval import BasicSceneGraphEvaluator, calculate_mR_from_evaluator_list
from lib.openimages_evaluation import task_evaluation_sg

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, args=None):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('sub_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('obj_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('rel_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))

    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 200

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())
        if args.distributed:
            losses += 0. * sum(p.sum() for p in model.parameters())  # to aviod sth wrong

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        if epoch != criterion.changing_epoch:
            optimizer.step()

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(sub_error=loss_dict_reduced['sub_error'])
        metric_logger.update(obj_error=loss_dict_reduced['obj_error'])
        metric_logger.update(rel_error=loss_dict_reduced['rel_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, args):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('sub_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('obj_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('rel_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # initilize evaluator
    # TODO merge evaluation programs
    if args.dataset == 'vg' or args.dataset == 'id':
        evaluator = {
            'sgdet': BasicSceneGraphEvaluator(mode='sgdet', multiple_preds=False),
            'sgcls': BasicSceneGraphEvaluator(mode='sgcls', multiple_preds=False),
            'predcls': BasicSceneGraphEvaluator(mode='predcls', multiple_preds=False)
        }
        if args.eval:
            evaluator_list = []
            for index, name in enumerate(data_loader.dataset.rel_categories):
                if index == 0:
                    continue
                # For per-relation evaluation, we usually only care about SGDet
                evaluator_list.append((
                    index, 
                    name, 
                    {
                        'sgdet': BasicSceneGraphEvaluator(mode='sgdet', multiple_preds=False),
                        'sgcls': BasicSceneGraphEvaluator(mode='sgcls', multiple_preds=False),
                        'predcls': BasicSceneGraphEvaluator(mode='predcls', multiple_preds=False)
                    }
                ))
        else:
            evaluator_list = None
    else:
        all_results = []

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    coco_evaluator = CocoEvaluator(base_ds, iou_types)

    for samples, targets in metric_logger.log_every(data_loader, 100, header):

        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(sub_error=loss_dict_reduced['sub_error'])
        metric_logger.update(obj_error=loss_dict_reduced['obj_error'])
        metric_logger.update(rel_error=loss_dict_reduced['rel_error'])

        if args.dataset == 'vg' or args.dataset == 'id':
            evaluate_rel_batch(outputs, targets, evaluator, evaluator_list)
        else:
            evaluate_rel_batch_oi(outputs, targets, all_results)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    results_summary = {}
    if args.dataset == 'vg' or args.dataset == 'id':
        results_summary['per_mode'] = {}
        for mode in ['sgdet', 'sgcls', 'predcls']:
            print(f"\n[{mode}] Results:")
            mode_stats = evaluator[mode].print_stats()
            results_summary['per_mode'][mode] = mode_stats
    else:
        task_evaluation_sg.eval_rel_results(all_results, 100, do_val=True, do_vis=False)

    if args.eval and (args.dataset == 'vg' or args.dataset == 'id'):
        results_summary['mean_recall'] = {}
        results_summary['mean_recall']['sgdet'] = calculate_mR_from_evaluator_list(evaluator_list, 'sgdet')
        results_summary['mean_recall']['sgcls'] = calculate_mR_from_evaluator_list(evaluator_list, 'sgcls')
        results_summary['mean_recall']['predcls'] = calculate_mR_from_evaluator_list(evaluator_list, 'predcls')

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()

    # Persist evaluation results to a JSON file for convenience
    try:
        if args.dataset == 'vg' or args.dataset == 'id':
            results_summary['dataset'] = args.dataset
            results_summary['stats'] = {k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}
            if 'coco_eval_bbox' in stats:
                results_summary['coco_eval_bbox'] = stats['coco_eval_bbox']
            out_dir = getattr(args, 'output_dir', None) or os.path.join(os.getcwd(), 'log')
            os.makedirs(out_dir, exist_ok=True)
            ts = time.strftime('%Y%m%d-%H%M%S')
            out_path = os.path.join(out_dir, f'eval_results_{args.dataset}_{ts}.json')
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(results_summary, f, ensure_ascii=False, indent=2)
            print(f"Saved evaluation summary to: {out_path}")
    except Exception as e:
        print(f"[Warn] Failed to save evaluation summary: {e}")

    return stats, coco_evaluator


def evaluate_rel_batch(outputs, targets, evaluator, evaluator_list):
    from util.box_ops import box_iou
    # Use simple greedy matching per GT relation (by IoU product)

    for batch_idx, target in enumerate(targets):
        # === Debug: print shape and GT predicate range once ===
        if batch_idx == 0:
            # print("rel_logits shape:", outputs['rel_logits'][batch_idx].shape)
            gt_rels_debug = target['rel_annotations'].cpu().numpy()
            # print("GT predicate min/max:", gt_rels_debug[:, 2].min(), gt_rels_debug[:, 2].max())

        # === GT info ===
        target_bboxes_scaled = rescale_bboxes(
            target['boxes'].cpu(), 
            torch.flip(target['orig_size'], dims=[0]).cpu()
        ).clone().numpy()
        gt_labels = target['labels'].cpu().clone().numpy()
        gt_rels = target['rel_annotations'].cpu().clone().numpy()  # [N_gt, 3]

        gt_entry = {
            'gt_classes': gt_labels,
            'gt_relations': gt_rels,
            'gt_boxes': target_bboxes_scaled
        }

        # === Model predictions ===
        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][batch_idx].cpu(), torch.flip(target['orig_size'], dims=[0]).cpu()).clone().numpy()
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][batch_idx].cpu(), torch.flip(target['orig_size'], dims=[0]).cpu()).clone().numpy()
        pred_sub_scores, pred_sub_classes = torch.max(outputs['sub_logits'][batch_idx].softmax(-1)[:, :-1], dim=1)
        pred_obj_scores, pred_obj_classes = torch.max(outputs['obj_logits'][batch_idx].softmax(-1)[:, :-1], dim=1)
        rel_scores = outputs['rel_logits'][batch_idx][:, 1:-1].softmax(-1).cpu().clone().numpy()  # [N_q, num_pred]

        N_q = rel_scores.shape[0]
        num_gt_rels = gt_rels.shape[0]

        # No Hungarian pre-compute here

        # ========================
        # 1. SGDet: original prediction
        # ========================
        pred_entry_sgdet = {
            'sub_boxes': sub_bboxes_scaled,
            'sub_classes': pred_sub_classes.cpu().clone().numpy(),
            'sub_scores': pred_sub_scores.cpu().clone().numpy(),
            'obj_boxes': obj_bboxes_scaled,
            'obj_classes': pred_obj_classes.cpu().clone().numpy(),
            'obj_scores': pred_obj_scores.cpu().clone().numpy(),
            'rel_scores': rel_scores
        }

        # ========================
        # 2. PredCls: use GT boxes/classes, align rel_scores via greedy IoU matching
        # ========================
        if num_gt_rels == 0:
            pred_entry_predcls = pred_entry_sgdet
        else:
            gt_sub_boxes = target_bboxes_scaled[gt_rels[:, 0]]
            gt_obj_boxes = target_bboxes_scaled[gt_rels[:, 1]]
            gt_sub_classes = gt_labels[gt_rels[:, 0]]
            gt_obj_classes = gt_labels[gt_rels[:, 1]]

            used_rel_scores = np.zeros((num_gt_rels, rel_scores.shape[1]), dtype=np.float32)
            if N_q > 0:
                gt_sub_boxes_t = torch.tensor(gt_sub_boxes)
                gt_obj_boxes_t = torch.tensor(gt_obj_boxes)
                pred_sub_boxes_t = torch.tensor(sub_bboxes_scaled)
                pred_obj_boxes_t = torch.tensor(obj_bboxes_scaled)
                for i in range(num_gt_rels):
                    iou_sub, _ = box_iou(gt_sub_boxes_t[i].unsqueeze(0), pred_sub_boxes_t)
                    iou_obj, _ = box_iou(gt_obj_boxes_t[i].unsqueeze(0), pred_obj_boxes_t)
                    pair_score = (iou_sub * iou_obj).squeeze(0)
                    j = int(pair_score.argmax().item())
                    used_rel_scores[i] = rel_scores[j]

            pred_entry_predcls = {
                'sub_boxes': gt_sub_boxes,
                'sub_classes': gt_sub_classes,
                'sub_scores': np.ones(num_gt_rels, dtype=np.float32),
                'obj_boxes': gt_obj_boxes,
                'obj_classes': gt_obj_classes,
                'obj_scores': np.ones(num_gt_rels, dtype=np.float32),
                'rel_scores': used_rel_scores
            }

        # ========================
        # 3. SGCls: use GT boxes; take subject/object classes and rel_scores from greedy matched predicted pair
        # Use dummy scores = 1.0 to avoid detection confidence bias
        # ========================
        if num_gt_rels == 0:
            pred_entry_sgcls = pred_entry_sgdet
        else:
            gt_sub_boxes = target_bboxes_scaled[gt_rels[:, 0]]
            gt_obj_boxes = target_bboxes_scaled[gt_rels[:, 1]]
            approx_sub_classes = np.zeros(num_gt_rels, dtype=np.int64)
            approx_obj_classes = np.zeros(num_gt_rels, dtype=np.int64)
            used_rel_scores_sgcls = np.zeros((num_gt_rels, rel_scores.shape[1]), dtype=np.float32)
            if N_q > 0:
                gt_sub_boxes_t = torch.tensor(gt_sub_boxes)
                gt_obj_boxes_t = torch.tensor(gt_obj_boxes)
                pred_sub_boxes_t = torch.tensor(sub_bboxes_scaled)
                pred_obj_boxes_t = torch.tensor(obj_bboxes_scaled)
                for i in range(num_gt_rels):
                    iou_sub, _ = box_iou(gt_sub_boxes_t[i].unsqueeze(0), pred_sub_boxes_t)
                    iou_obj, _ = box_iou(gt_obj_boxes_t[i].unsqueeze(0), pred_obj_boxes_t)
                    pair_score = (iou_sub * iou_obj).squeeze(0)
                    j = int(pair_score.argmax().item())
                    approx_sub_classes[i] = int(pred_sub_classes[j].item())
                    approx_obj_classes[i] = int(pred_obj_classes[j].item())
                    used_rel_scores_sgcls[i] = rel_scores[j]

            # Use dummy scores = 1.0 for SGCls
            approx_sub_scores = np.ones(num_gt_rels, dtype=np.float32)
            approx_obj_scores = np.ones(num_gt_rels, dtype=np.float32)

            pred_entry_sgcls = {
                'sub_boxes': gt_sub_boxes,
                'sub_classes': np.array(approx_sub_classes),
                'sub_scores': approx_sub_scores,
                'obj_boxes': gt_obj_boxes,
                'obj_classes': np.array(approx_obj_classes),
                'obj_scores': approx_obj_scores,
                'rel_scores': used_rel_scores_sgcls
            }

        # === Evaluate all three modes ===
        evaluator['sgdet'].evaluate_scene_graph_entry(gt_entry, pred_entry_sgdet)
        evaluator['sgcls'].evaluate_scene_graph_entry(gt_entry, pred_entry_sgcls)
        evaluator['predcls'].evaluate_scene_graph_entry(gt_entry, pred_entry_predcls)

        # Per-relation evaluator for all modes
        if evaluator_list is not None:
            for pred_id, _, evaluator_rel in evaluator_list:
                gt_entry_rel = gt_entry.copy()
                mask = np.in1d(gt_entry_rel['gt_relations'][:, -1], pred_id)
                gt_entry_rel['gt_relations'] = gt_entry_rel['gt_relations'][mask, :]
                if gt_entry_rel['gt_relations'].shape[0] == 0:
                    continue
                evaluator_rel['sgdet'].evaluate_scene_graph_entry(gt_entry_rel, pred_entry_sgdet)
                evaluator_rel['sgcls'].evaluate_scene_graph_entry(gt_entry_rel, pred_entry_sgcls)
                evaluator_rel['predcls'].evaluate_scene_graph_entry(gt_entry_rel, pred_entry_predcls)


def evaluate_rel_batch_oi(outputs, targets, all_results):

    for batch, target in enumerate(targets):
        target_bboxes_scaled = rescale_bboxes(target['boxes'].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy() # recovered boxes with original size

        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()

        pred_sub_scores, pred_sub_classes = torch.max(outputs['sub_logits'][batch].softmax(-1)[:, :-1], dim=1)
        pred_obj_scores, pred_obj_classes = torch.max(outputs['obj_logits'][batch].softmax(-1)[:, :-1], dim=1)

        rel_scores = outputs['rel_logits'][batch][:, :-1].softmax(-1)

        relation_idx = target['rel_annotations'].cpu().numpy()
        gt_sub_boxes = target_bboxes_scaled[relation_idx[:, 0]]
        gt_sub_labels = target['labels'][relation_idx[:, 0]].cpu().clone().numpy()
        gt_obj_boxes = target_bboxes_scaled[relation_idx[:, 1]]
        gt_obj_labels = target['labels'][relation_idx[:, 1]].cpu().clone().numpy()

        img_result_dict = {'sbj_boxes': sub_bboxes_scaled,
                           'sbj_labels': pred_sub_classes.cpu().clone().numpy(),
                           'sbj_scores': pred_sub_scores.cpu().clone().numpy(),
                           'obj_boxes': obj_bboxes_scaled,
                           'obj_labels': pred_obj_classes.cpu().clone().numpy(),
                           'obj_scores': pred_obj_scores.cpu().clone().numpy(),
                           'prd_scores': rel_scores.cpu().clone().numpy(),
                           'image': str(target['image_id'].item())+'.jpg',
                           'gt_sbj_boxes': gt_sub_boxes,
                           'gt_sbj_labels': gt_sub_labels,
                           'gt_obj_boxes': gt_obj_boxes,
                           'gt_obj_labels': gt_obj_labels,
                           'gt_prd_labels': relation_idx[:, 2]
                           }
        all_results.append(img_result_dict)



