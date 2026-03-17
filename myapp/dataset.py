'''数据集处理'''

import matplotlib.pyplot as plt
from torchvision.ops import box_convert
import torch
import os
import json
from PIL import Image
from datetime import datetime
from industry_hazard.infer_class_backup import annotate
from collections import defaultdict
from pycocotools.coco import COCO
import cv2

class IndustrySGGDataset():
    def __init__(self, img_path, output_label_path, classes, rel_classes):
        self.IMG_PATH = img_path
        self.OUTPUT_LABEL_PATH = output_label_path
        self.CLASSES = classes
        self.REL_CLASSES = rel_classes

        train_coco = COCO(os.path.join(self.OUTPUT_LABEL_PATH, 'train.json'))
        val_coco = COCO(os.path.join(self.OUTPUT_LABEL_PATH, 'val.json'))
        test_coco = COCO(os.path.join(self.OUTPUT_LABEL_PATH, 'test.json'))
        self.coco = {'train': train_coco, 'val': val_coco, 'test': test_coco}
        with open(os.path.join(self.OUTPUT_LABEL_PATH, 'rel.json'), 'r') as f:
            self.coco_rel = json.load(f)

        self.name2id = {}
        self.id2name = {}

        for split, split_coco in self.coco.items():
            for k, v in split_coco.imgs.items():
                self.name2id[v['file_name']] = {'split': split, 'id': k}
                self.id2name[k] = {'split': split, 'file_name': v['file_name']}
    
    def count_objects_and_relations(self):
        # 统计图像、标注和关系的总数
        imageCount = sum([len(x.imgs) for x in self.coco.values()])
        annotationCount = sum([len(x.anns) for x in self.coco.values()])
        relationCount = sum([sum(list(map(len, x))) for x in self.coco_rel.values() if x != 'rel_categories'])
        
        # 统计每个类别的对象数量
        object_counts_dict = {cls: 0 for cls in self.CLASSES}
        for split, split_coco in self.coco.items():
            for ann in split_coco.anns.values():
                cat_id = ann['category_id']
                cat_name = split_coco.cats[cat_id]['name']
                object_counts_dict[cat_name] += 1
        
        # 统计每种关系的数量
        relation_counts_dict = {rel: 0 for rel in self.REL_CLASSES}
        for split, img_rels in self.coco_rel.items():
            if split == 'rel_categories':
                continue
            for rels in img_rels.values():
                for rel in rels:
                    relation_counts_dict[self.REL_CLASSES[rel[2]]] += 1
        
        return {
            'imageCount': imageCount,
            'annotationCount': annotationCount,
            'relationCount': relationCount,
            'object_counts_dict': object_counts_dict,
            'relation_counts_dict': relation_counts_dict
        }
    
    def _get_id(self, id):
        img_id = list(self.id2name.keys())[id]
        split = self.id2name[img_id]['split']
        annos = self.coco[split].imgToAnns[img_id]
        file_name = self.id2name[img_id]['file_name']
        rels = self.coco_rel[split][str(img_id)]
        return file_name, annos, rels


    def show_one_image_with_name(self, id):
        file_name, annos, rels = self._get_id(id)
        
        boxes = [x['bbox'] for x in annos]
        labels = [x['category_id'] for x in annos]
        labels = [self.CLASSES[i] for i in labels]

        img = Image.open(os.path.join(self.IMG_PATH, file_name))

        # print(boxes)

        # with open(os.path.join(OUTPUT_LABEL_PATH, 'rel.json'), 'r') as f:
        #     b = json.load(f)
        # rels = b[split][str(image_id)]
        boxes = [[round(x[0]/img.width, 3), round(x[1]/img.height, 3), round((x[0]+x[2])/img.width, 3), round((x[1]+x[3])/img.height, 3)] for x in boxes]

        annotated_frame = annotate(image_source=img, boxes=torch.tensor(boxes), phrases=list(labels))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"dataset_image_{timestamp}.jpg"
        cv2.imwrite('./uploads/'+filename, annotated_frame)

        

        cnt_dic = defaultdict(int)
        for i, x in enumerate(labels):
            cnt_dic[x] += 1
            labels[i] = x + '_' + str(cnt_dic[x])
        rels = [(labels[rel[0]], self.REL_CLASSES[rel[2]], labels[rel[1]]) for rel in rels]
        
        box_info = ''
        for label, box in zip(labels, boxes):
            box_info += label + ': ' + str(box) + ', '
        box_info = box_info[:-2]
        
        rels_info = ', '.join(['(' + ', '.join(rel) + ')' for rel in rels])
        return filename, boxes, labels, rels, box_info, rels_info
    



# def show_one_image(img, labels, boxes, rels, CLASSES, REL_CLASSES):
#     fig, axs = plt.subplots(ncols=len(rels), nrows=1, figsize=(22, 3))
#     boxes = box_convert(boxes=torch.tensor(boxes), in_fmt="cxcywh", out_fmt="xywh")
#     for ax_i, rel in zip(axs.T, rels):
#         ax = ax_i
#         ax.imshow(img)
#         box1 = boxes[rel[0]]
#         box2 = boxes[rel[1]]
        
#         # xywh
#         ax.add_patch(plt.Rectangle((box1[0], box1[1]), box1[2], box1[3],
#                                     fill=False, color='blue', linewidth=2.5))
#         ax.add_patch(plt.Rectangle((box2[0], box2[1]), box2[2], box2[3],
#                                     fill=False, color='orange', linewidth=2.5))
#         ax.axis('off')
#         ax.set_title(CLASSES[labels[rel[0]]]+' '+REL_CLASSES[rel[2]]+' '+CLASSES[labels[rel[1]]], fontsize=10)
    
#     fig.tight_layout()
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     filename = f'dataset_image_{timestamp}.jpg'
#     plt.savefig('./uploads/'+filename)
#     return filename
