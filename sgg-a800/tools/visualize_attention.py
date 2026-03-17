import argparse
import os
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

from models import build_model
from util.box_ops import box_cxcywh_to_xyxy


def load_image(path):
    img = Image.open(path).convert('RGB')
    return img


def _load_category_names(args):
    """Load object and relation names from the annotation folder.
    - Object names from categories in test/val/train json (first available)
    - Relation names from rel.json (key: rel_categories)
    Returns (obj_id_to_name: dict[int,str], rel_id_to_name: list[str])
    """
    obj_map = {}
    ann_dir = Path(args.ann_path)
    # try several files to find categories
    for fname in ("test.json", "val.json", "train.json"):
        f = ann_dir / fname
        if f.exists():
            try:
                data = json.loads((ann_dir / fname).read_text(encoding='utf-8'))
                if 'categories' in data:
                    for c in sorted(data['categories'], key=lambda x: int(x.get('id', 0))):
                        obj_map[int(c['id'])] = str(c.get('name', c['id']))
                    break
            except Exception:
                pass

    rel_map = []
    rel_json = ann_dir / 'rel.json'
    if rel_json.exists():
        try:
            rel_map = json.loads(rel_json.read_text(encoding='utf-8')).get('rel_categories', [])
        except Exception:
            rel_map = []
    return obj_map, rel_map


def _to_xyxy_pixels(boxes_norm, w0, h0):
    xyxy = box_cxcywh_to_xyxy(boxes_norm)
    scale = torch.tensor([w0, h0, w0, h0], device=xyxy.device)
    return (xyxy * scale).cpu().numpy()


def _extract_attn_grid(outputs):
    """Return (maps, Hf, Wf) where maps is a tensor [T,Hf,Wf] from last decoder layer.
    Handles shapes [L,T,B,S] or [L,B,T,S] from MultiheadAttention averaged weights.
    If the source length S != Hf*Wf, returns (None, None, None).
    """
    attn = outputs.get('attn_maps', None)
    feat_hw = outputs.get('feat_hw', None)
    if attn is None or feat_hw is None:
        return None, None, None
    Hf, Wf = int(feat_hw[0]), int(feat_hw[1])
    # We expect either [layers, batch, T, S] or [layers, T, batch, S]
    if attn.dim() == 4:
        L, D1, D2, S = attn.shape
        # pick the dimension with size==1 as batch dim
        if D1 == 1 and D2 != 1:  # [L, 1, T, S]
            last = attn[-1, 0, :, :]
        elif D2 == 1 and D1 != 1:  # [L, T, 1, S]
            last = attn[-1, :, 0, :]
        else:
            # fallback to assuming [L, batch, T, S]
            last = attn[-1, 0, :, :]
    elif attn.dim() == 3:
        # [layers, T, S]
        last = attn[-1]
        S = last.shape[-1]
    else:
        return None, None, None
    if last.shape[-1] != Hf * Wf:
        return None, None, None
    return last.reshape(-1, Hf, Wf), Hf, Wf


@torch.no_grad()
def run_once(args):
    device = torch.device(args.device)

    model, criterion, post = build_model(args)
    model.to(device)
    model.eval()

    if args.ckpt and os.path.isfile(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location='cpu')
        model.load_state_dict(ckpt['model'], strict=False)

    # transforms (tensor + normalize; no resize)
    from dataset import transforms as T
    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    pil = load_image(args.image)
    w0, h0 = pil.size
    img, _ = tfm(pil, {})
    samples = img.unsqueeze(0).to(device)

    outputs = model(samples)

    # boxes/classes decoded like evaluation
    sub_boxes = _to_xyxy_pixels(outputs['sub_boxes'][0], w0, h0)
    obj_boxes = _to_xyxy_pixels(outputs['obj_boxes'][0], w0, h0)

    sub_prob = outputs['sub_logits'][0].softmax(-1)
    obj_prob = outputs['obj_logits'][0].softmax(-1)
    sub_scores, sub_ids = torch.max(sub_prob[:, :-1], dim=1)
    obj_scores, obj_ids = torch.max(obj_prob[:, :-1], dim=1)

    rel_prob = outputs['rel_logits'][0][:, 1:-1].softmax(-1)
    rel_conf_t, rel_local = torch.max(rel_prob, dim=1)
    rel_ids = (rel_local + 1).cpu().numpy()

    sub_cls = sub_ids.cpu().numpy()
    obj_cls = obj_ids.cpu().numpy()
    rel_conf = rel_conf_t.cpu().numpy()

    # names
    obj_id_to_name, rel_id_to_name = _load_category_names(args)
    def name_obj(cid):
        return obj_id_to_name.get(int(cid), str(int(cid)))
    def name_rel(rid):
        rid = int(rid)
        if 0 <= rid < len(rel_id_to_name):
            return str(rel_id_to_name[rid])
        return str(rid)

    # attention grid (one map per triplet)
    attn_grid, Hf, Wf = _extract_attn_grid(outputs)

    # Top-K by relation confidence
    idxs = np.argsort(-rel_conf)[:args.topk]

    out_dir = Path(args.outdir); out_dir.mkdir(parents=True, exist_ok=True)
    meta = []

    # color scheme: subject=orange, object=blue
    col_sub = (255, 165, 0)
    col_obj = (0, 0, 255)

    import cv2
    for rank, t in enumerate(idxs, start=1):
        heat_path = None
        overlay_path = None
        if attn_grid is not None and t < attn_grid.shape[0]:
            grid = attn_grid[t].detach().cpu().numpy()
            grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-6)
            grid_up = cv2.resize(grid, (w0, h0), interpolation=cv2.INTER_NEAREST)
            heat_color = cv2.applyColorMap((grid_up * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
            heat_img = Image.fromarray(heat_color)
            heat_path = out_dir / f"{Path(args.image).stem}_q{rank}_heat.png"
            heat_img.save(heat_path)

            over = Image.fromarray((0.5 * np.array(pil) + 0.5 * heat_color).astype(np.uint8))
            draw_o = ImageDraw.Draw(over)
            sb = sub_boxes[t].astype(int).tolist(); ob = obj_boxes[t].astype(int).tolist()
            draw_o.rectangle(sb, outline=col_sub, width=3)
            draw_o.rectangle(ob, outline=col_obj, width=3)
            overlay_path = out_dir / f"{Path(args.image).stem}_q{rank}_overlay.png"
            over.save(overlay_path)

        # also save a clean pair image with only two boxes, no heatmap
        pair = pil.copy(); draw_p = ImageDraw.Draw(pair)
        sb = sub_boxes[t].astype(int).tolist(); ob = obj_boxes[t].astype(int).tolist()
        draw_p.rectangle(sb, outline=col_sub, width=3)
        draw_p.rectangle(ob, outline=col_obj, width=3)
        pair_path = out_dir / f"{Path(args.image).stem}_q{rank}_pair.png"
        pair.save(pair_path)

        meta.append({
            'rank': int(rank),
            'triplet_index': int(t),
            'subject_box_xyxy': sub_boxes[t].astype(float).tolist(),
            'object_box_xyxy': obj_boxes[t].astype(float).tolist(),
            'subject': name_obj(sub_cls[t]),
            'predicate': name_rel(rel_ids[t]),
            'object': name_obj(obj_cls[t]),
            'relation_confidence': float(rel_conf[t]),
            'heatmap_path': str(heat_path) if heat_path is not None else None,
            'overlay_path': str(overlay_path) if overlay_path is not None else None,
            'pair_path': str(pair_path),
        })

    # backbone heatmap (channel-sum)
    back = outputs.get('backbone_feats', None)
    if back is not None:
        b = back[0] if back.dim() == 4 else back
        act = b.abs().sum(0).cpu().numpy()
        act = (act - act.min()) / (act.max() - act.min() + 1e-6)
        act_up = cv2.resize(act, (w0, h0), interpolation=cv2.INTER_NEAREST)
        act_color = cv2.applyColorMap((act_up * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
        over = Image.fromarray((0.5 * np.array(pil) + 0.5 * act_color).astype(np.uint8))
        over.save(out_dir / f"{Path(args.image).stem}_backbone.png")

    # save meta json (strings, not IDs)
    meta_path = out_dir / f"{Path(args.image).stem}_meta.json"
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump({'image': args.image,
                   'triplets': meta}, f, ensure_ascii=False, indent=2)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--lr_drop', default=100, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')

    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")
    # * Backbone
    parser.add_argument('--backbone', default='vmamba', type=str,
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")

    # * Transformer
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_entities', default=100, type=int,
                        help="Number of query slots")
    parser.add_argument('--num_triplets', default=200, type=int,
                        help="Number of query slots")
    parser.add_argument('--pre_norm', action='store_true')

    # Loss
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")
    # * Matcher
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_iou_threshold', default=0.7, type=float,
                        help="giou box coefficient in the matching cost")

    # * Loss coefficients
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--rel_loss_coef', default=1, type=float)
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")

    # dataset parameters
    parser.add_argument('--dataset', default='id')
    parser.add_argument('--ann_path', default='/home/wjw/industry_datasets/captions_remix/', type=str)
    parser.add_argument('--img_folder', default='/home/wjw/industry_datasets/all_imgs/', type=str)
    # parser.add_argument('--dataset', default='vg')
    # parser.add_argument('--ann_path', default='/hdd1/datasets/VG/', type=str)
    # parser.add_argument('--img_folder', default='/hdd1/datasets/VG/VG_100K/', type=str)

    parser.add_argument('--output_dir', default='./ckpt_resnet_id_finetune_debias/',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='/home/wjw/checkpoints/ckpt_mamba_id_finetune/checkpoint0029.pth', help='resume from checkpoint')
    parser.add_argument('--base', default='', help='base from checkpoint')
    parser.add_argument('--debias', action='store_true')  # only use when start to debias
    parser.add_argument('--forzen', action='store_true')  # only use when forze backbone and encoder

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=4, type=int)

    # distributed training parameters
    parser.add_argument('--world_size', default=8, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    parser.add_argument('--return_interm_layers', action='store_true',
                        help="Return the fpn if there is the tag")
    
    parser.add_argument('--kge_set', default='id', type=str)
    parser.add_argument('--kgemodel', default='ica', type=str)
    parser.add_argument('--kgemodel_path', default='./kge/pth/', type=str)
    parser.add_argument('--vmamba_backbone', default='/home/wjw/sgg/models/vmamba/vssm1_tiny_0230s_ckpt_epoch_264.pth', type=str)
    parser.add_argument('--vmamba_config', default='/home/wjw/sgg/models/vmamba/classification/configs/vssm/vmambav2v_tiny_224.yaml', type=str)

    parser.add_argument('--image', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--outdir', default='vis_out')
    parser.add_argument('--topk', type=int, default=5)
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    run_once(args)

