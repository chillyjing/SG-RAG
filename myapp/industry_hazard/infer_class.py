from PIL import Image
import torch
import torchvision.transforms as T
from .models import build_model
import os
from .kge.model_api import KGEModel
from .kge.utils import query_triples, get_mappings
from torchvision.ops import box_iou
import cv2
from typing import List, Optional, Union
from supervision.detection.core import Detections
from supervision.draw.color import Color, ColorPalette
import numpy as np
from collections import defaultdict
from datetime import datetime


class Args:
    def __init__(self):
        pass


def get_args_parser():
    parser = Args()
    parser.lr_backbone = 1e-5
    parser.dataset = 'id'
    parser.position_embedding = 'sine'
    parser.backbone = 'vmamba' # resnet50
    parser.dilation = False

    parser.enc_layers = 6
    parser.dec_layers = 6
    parser.dim_feedforward = 2048
    parser.hidden_dim = 256
    parser.dropout = 0.1
    parser.nheads = 8
    parser.num_entities = 100
    parser.num_triplets = 200
    parser.pre_norm = False

    parser.aux_loss = True
    parser.device = 'cuda'
    parser.resume = 'checkpoint_id.pth'
    parser.set_cost_class = 1
    parser.set_cost_bbox = 5
    parser.set_cost_giou = 2
    parser.set_iou_threshold = 0.7
    parser.bbox_loss_coef = 5
    parser.giou_loss_coef = 2
    parser.rel_loss_coef = 1
    parser.eos_coef = 0.1
    parser.return_interm_layers = False

    parser.kge_set = 'concept_oneke'
    parser.kgemodel = 'ica'
    parser.kgemodel_path = './industry_hazard/kge/pth/'
    parser.kge_entity = './industry_hazard/kge/data/id_oneke/train.txt'
    parser.vmamba_backbone = './industry_hazard/models/vmamba/vssm1_tiny_0230s_ckpt_epoch_264.pth'
    parser.vmamba_config = './industry_hazard/models/vmamba/classification/configs/vssm/vmambav2v_tiny_224.yaml'
    return parser



def build_kgemodel(args):
    assert args.kgemodel in ['ica', 'sattle-twomult', 'sattle-tucker']
    model_path = os.path.join(args.kgemodel_path, args.kge_set)
    model_params = os.path.join(model_path, f'{args.kgemodel}_model.pth')
    model_config = os.path.join(model_path, f'{args.kgemodel}_params.json')
    model = KGEModel(model_params=model_params, model_config=model_config)
    return model


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
    
    def find(self, i):
        # 查找根节点，并查集
        if self.parent[i] == i: # 找到了根节点
            return i
        else: # 查找上一级节点
            root = self.find(self.parent[i])
            self.parent[i] = root
            return root
    
    def union(self, x, y):
        xroot = self.find(x)
        yroot = self.find(y)
        if xroot == yroot:
            return

        if xroot < yroot:
            xroot, yroot = yroot, xroot
        self.parent[xroot] = yroot



def process_sg(subs, objs, sub_boxes, obj_boxes, limit=0.75):
    n = 2 * len(subs)
    uf = UnionFind(n)

    entities = subs + objs
    boxes = torch.concat((sub_boxes, obj_boxes), dim=0)
    iou = box_iou(boxes, boxes)
    for i in range(len(entities)):
        for j in range(i + 1, len(entities)):
            if entities[i] == entities[j] and iou[i, j] >= limit:
                uf.union(i, j)

    # 查找所有父节点
    clusters = defaultdict(list)
    for i in range(n):
        root = uf.find(i)
        clusters[root].append(i)

    general_boxes = {}
    _entities = [''] * n
    count = defaultdict(int)
    for k, v in clusters.items():
        box = boxes[v].mean(dim=0)
        entity = entities[k] 
        count[entity] += 1
        entity = entity + '_' + str(count[entity])

        for i in v:
            
            _entities[i] = entity
            general_boxes[entity] = [round(x, 3) for x in box.tolist()]
    
    _subs = _entities[: n//2]
    _objs = _entities[n//2 + 1:]

    return _subs, _objs, general_boxes

def box_cxcywh_to_xyxy(x):
        x_c, y_c, w, h = x.unbind(1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
             (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=1)

#重新缩放边界框到指定尺寸
def rescale_bboxes(out_bbox, size, device):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=device)
    return b

def annotate(image_source: Image, boxes: torch.Tensor, phrases: List[str]) -> np.ndarray:
    image_source = np.asarray(image_source) #ignore:type
    h, w, _ = image_source.shape
    boxes = boxes * torch.Tensor([w, h, w, h])
    # xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
    xyxy = boxes.numpy()
    detections = Detections(xyxy=xyxy)

    box_annotator = BoxAnnotator()
    annotated_frame = cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR)
    annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections, labels=phrases)
    return annotated_frame



class BoxAnnotator:
    """
    A class for drawing bounding boxes on an image using detections provided.

    Attributes:
        color (Union[Color, ColorPalette]): The color to draw the bounding box,
            can be a single color or a color palette
        thickness (int): The thickness of the bounding box lines, default is 2
        text_color (Color): The color of the text on the bounding box, default is white
        text_scale (float): The scale of the text on the bounding box, default is 0.5
        text_thickness (int): The thickness of the text on the bounding box,
            default is 1
        text_padding (int): The padding around the text on the bounding box,
            default is 5

    """

    def __init__(
        self,
        color: Union[Color, ColorPalette] = ColorPalette.DEFAULT,
        thickness: int = 2,
        text_color: Color = Color.BLACK,
        text_scale: float = 0.5,
        text_thickness: int = 1,
        text_padding: int = 10,
    ):
        self.color: Union[Color, ColorPalette] = color
        self.thickness: int = thickness
        self.text_color: Color = text_color
        self.text_scale: float = text_scale
        self.text_thickness: int = text_thickness
        self.text_padding: int = text_padding

    def annotate(
        self,
        scene: np.ndarray,
        detections: Detections,
        labels: Optional[List[str]] = None,
        skip_label: bool = False,
    ) -> np.ndarray:
        """
        Draws bounding boxes on the frame using the detections provided.

        Args:
            scene (np.ndarray): The image on which the bounding boxes will be drawn
            detections (Detections): The detections for which the
                bounding boxes will be drawn
            labels (Optional[List[str]]): An optional list of labels
                corresponding to each detection. If `labels` are not provided,
                corresponding `class_id` will be used as label.
            skip_label (bool): Is set to `True`, skips bounding box label annotation.
        Returns:
            np.ndarray: The image with the bounding boxes drawn on it

        Example:
            ```python
            import supervision as sv

            classes = ['person', ...]
            image = ...
            detections = sv.Detections(...)

            box_annotator = sv.BoxAnnotator()
            labels = [
                f"{classes[class_id]} {confidence:0.2f}"
                for _, _, confidence, class_id, _ in detections
            ]
            annotated_frame = box_annotator.annotate(
                scene=image.copy(),
                detections=detections,
                labels=labels
            )
            ```
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
            class_id = (
                detections.class_id[i] if detections.class_id is not None else None
            )
            idx = class_id if class_id is not None else i
            color = (
                self.color.by_idx(idx)
                if isinstance(self.color, ColorPalette)
                else self.color
            )
            cv2.rectangle(
                img=scene,
                pt1=(x1, y1),
                pt2=(x2, y2),
                color=color.as_bgr(),
                thickness=self.thickness,
            )
            if skip_label:
                continue

            text = (
                f"{class_id}"
                if (labels is None or len(detections) != len(labels))
                else labels[i]
            )

            text_width, text_height = cv2.getTextSize(
                text=text,
                fontFace=font,
                fontScale=self.text_scale,
                thickness=self.text_thickness,
            )[0]

            text_x = x1 + self.text_padding
            text_y = y1 - self.text_padding

            text_background_x1 = x1
            text_background_y1 = y1 - 2 * self.text_padding - text_height

            text_background_x2 = x1 + 2 * self.text_padding + text_width
            text_background_y2 = y1

            cv2.rectangle(
                img=scene,
                pt1=(text_background_x1, text_background_y1),
                pt2=(text_background_x2, text_background_y2),
                color=color.as_bgr(),
                thickness=cv2.FILLED,
            )
            cv2.putText(
                img=scene,
                text=text,
                org=(text_x, text_y),
                fontFace=font,
                fontScale=self.text_scale,
                color=self.text_color.as_rgb(),
                thickness=self.text_thickness,
                lineType=cv2.LINE_AA,
            )
        return scene

#目标检测、关系检测、场景图构建
class SGGInfer(object):
    def __init__(self) -> None:
        self.args = get_args_parser()
        self.transform = T.Compose([
            T.Resize(512),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        tags = ['glove', 'goggles', 'helmet', 'mask', 'shoe', 'suit', 'vest', 'forklift', 'person', 'chair', 'truck', 'package', 'crane',
             'shovel', 'container', 'tool', 'bin', 'elevator', 'barefoot', 'barehands'] # 'stool', 'scaffold'
        self.CLASSES = ['N/A'] + tags
        self.REL_CLASSES = ['__background__', 'wears', 'holds', 'drives', 'using', 'looking at', 'near', 'on', 'above', 'under', 'behind', 'part of']
        self.device = self.args.device
        self.entities2ids, _, _, _ = get_mappings(
            [self.args.kge_entity]
        )
        self.load_model()
        
    
    def load_model(self):
        # sgg model
        self.model, _, _ = build_model(self.args)
        self.model.to(self.device)
        ckpt = torch.load(self.args.resume)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()

        # kge model
        self.kge_model = build_kgemodel(self.args)


    def load_img(self, img_path):
        im = Image.open(img_path).convert('RGB')
        return im
    
    def get_sg(self, im, topk=10, threshold=0.3):
        # mean-std normalize the input image (batch-size: 1)
        img = self.transform(im.convert('RGB')).unsqueeze(0).to(self.device)
        outputs = self.model(img)

        # keep only predictions with 0.+ confidence
        probas = outputs['rel_logits'].softmax(-1)[0, :, :-1]
        probas_sub = outputs['sub_logits'].softmax(-1)[0, :, :-1]
        probas_obj = outputs['obj_logits'].softmax(-1)[0, :, :-1]
        keep = torch.logical_and(probas.max(-1).values > threshold, torch.logical_and(probas_sub.max(-1).values > threshold,
                                                                                probas_obj.max(-1).values > threshold))
        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][0, keep], im.size, self.device)
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][0, keep], im.size, self.device)

        keep_queries = torch.nonzero(keep, as_tuple=True)[0]
        indices = torch.argsort(-probas[keep_queries].max(-1)[0] * probas_sub[keep_queries].max(-1)[0] * probas_obj[keep_queries].max(-1)[0])[:topk]
        keep_queries = keep_queries[indices]

        subs = [self.CLASSES[i] for i in probas_sub[keep_queries.tolist()].argmax(-1)]
        objs = [self.CLASSES[i] for i in probas_obj[keep_queries.tolist()].argmax(-1)]
        rels = [self.REL_CLASSES[i] for i in probas[keep_queries.tolist()].argmax(-1)]
        hw = torch.tensor([im.width, im.height, im.width, im.height]).to('cuda')
        sub_boxes = sub_bboxes_scaled[indices.tolist(), :] / hw
        obj_boxes = obj_bboxes_scaled[indices.tolist(), :] / hw

        
        return (subs, objs, rels), (sub_boxes, obj_boxes)

    def get_kg(self, sg, topk=5, threshold=0.8):
        subs, objs, rels = sg
        rels += ['not '+x for x in rels]
        # TODO get knowledge and context
        entities = set(subs + objs)
        result = []
        for x in entities:
            result += self.kge_model.query(x, topk=topk, threshold=threshold)
        # print(result)
        triples = self.kge_model.query_triples(result, self.args.kge_entity, rels=rels)
        return triples, [entity for entity in entities if entity in self.entities2ids]
    
    def text_process(self, sg, sg_box, kg, instruct, use_kg='true', use_sg='true'):
        # parse 文本拼接，调用算法3
        subs, objs, rels = sg
        sub_boxes, obj_boxes = sg_box
        triples = kg

        _subs, _objs, general_boxes = process_sg(subs, objs, sub_boxes, obj_boxes)

        sg_triple = [(sub, rel, obj) for sub, obj, rel in zip(_subs, _objs, rels) if sub != obj]
        context = ', '.join([f"({', '.join(x)})" for x in sg_triple])
        box_context = ', '.join([f'{k}: {v}' for k, v in general_boxes.items()])
        
        triples = [', '.join(triple) for triple in triples]
        triples = '(' + '), ('.join(triples) + ')'

        
        text = '' # instruct + '\n'
        if use_kg == 'true':
            text += f'可能相关的规则知识: {triples};\n'
        if use_sg == 'true':
            text += f'目标框: {box_context};\n场景图: {context};'
            
        
        return text, general_boxes, sg_triple
    
    def infer(self, im, sg=None, sg_box=None, kg=None, kg_topk=5, kg_threshold=0.8, sg_topk=10, sg_threshold=0.3, use_kg='true', use_sg='true'):
        ### 图30
        instruct = '判断场景是否存在的所有关于工业场景的安全隐患或危险，并给出这些安全隐患，你应该先给出分析过程，最后给出判断。如果存在工人安全防护上的危险，回答A；如果工人存在一定的危险行为或操作，回答B；如果事故危险已经发生，回答C；如果以上都不存在，即没有安全隐患或危险，回答D。请务必以中文回答问题。'
        if sg is None or sg_box is None:
            sg, sg_box = self.get_sg(im, sg_topk, sg_threshold)

        if kg is None:
            kg, entities = self.get_kg(sg, kg_topk, kg_threshold)
        text, general_boxes, sg_triple = self.text_process(sg, sg_box, kg, instruct, use_kg, use_sg)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if len(general_boxes) > 0:
            annotated_frame = annotate(image_source=im, boxes=torch.tensor(list(general_boxes.values())), phrases=list(general_boxes.keys()))
            filename = f"annotated_image_{timestamp}.jpg"
            cv2.imwrite('./uploads/'+filename, annotated_frame)
        else:
            filename = f'tmp_{timestamp}.jpg'
            im.save('./uploads/'+filename)

        return filename, text, entities, general_boxes, sg_triple, kg
    
    def few_shot(self, instruct, use_kg=True, use_box=True, use_sg=True):

        example_texts = {
            'text1': {
                'sg': '目标检测: {person_1: [0.618, 0.373, 0.776, 0.81], person_2: [0.832, 0.476, 0.998, 0.971], suit_1: [0.625, 0.45, 0.776, 0.776], shoe_1: [0.841, 0.933, 0.897, 0.971], shoe_2: [0.832, 0.904, 0.873, 0.935], shoe_3: [0.666, 0.772, 0.7, 0.81], shoe_4: [0.618, 0.752, 0.651, 0.786]}.',
                'box': '场景关系: [(person_2, wears, shoe_1), (person_2, wears, shoe_2)]',
                'kg': '知识图谱规则: [(person, wears, clothing), (person, wears, facemask), (person, wears, device), (person, wears, protection), (totallyencapsulating, wears, suit), (person, wears, suit), (person, wears, helmet), (person, wears, goggles), (person, wears, shoe), (person, wears, vest), (person, wears, glove)].\n',
                'answer_kg': '1)首先让我们分析图片中的场景，图片中是一个工厂，右侧有两位工人，左侧工人非常靠近生产设备，右侧工人手里拿着笔记本，可能是监管员，生产设备旁边包含很多管道，可能是一个化工车间。\n2)接下来让我们分析哪些规则知识有用，考虑到化工车间中，工人需要穿戴一些防护设备，因此这些知识三元组是有用的：(person, wears, clothing), (person, wears, facemask), (person, wears, protection), (person, wears, suit), (person, wears, helmet), (person, wears, goggles), (person, wears, shoe), (person, wears, vest), (person, wears, glove)。\n3)结合上述图片和知识，我们在图像中发现左侧工人没有穿戴任何防护设备，包括防护服，手套，靴子，护目镜等装备。\n因此结果是：\nB',
                'answer_no_kg': '首先让我们分析图片中的场景，图片中是一个工厂，右侧有两位工人，左侧工人非常靠近生产设备，右侧工人手里拿着笔记本，可能是监管员，生产设备由许多管道构成，可能是一个化工车间，我们在图像中发现左侧工人没有穿戴任何防护设备，包括防护服，手套，靴子，护目镜等装备。\n因此结果是：\nC',
                'result': 'C'
            },
            'text2': {
                'box': '目标检测：{person_1: [0.738, 0.257, 0.889, 0.688], person_2: [0.0, 0.411, 0.264, 0.998], person_3: [0.111, 0.243, 0.284, 0.536], mask_1: [0.817, 0.334, 0.853, 0.375], person_4: [0.625, 0.197, 0.726, 0.815]}.',
                'sg': '场景关系：[(person_1, wears, mask_1), (person_2, near, person_3), (person_3, near, person_2)]',
                'kg': '知识图谱规则: [(person, wears, clothing), (person, wears, facemask), (occupant, wears, mask), (person, wears, device), (person, wears, protection), (person, near, object), (person, wears, suit), (person, wears, helmet), (person, wears, goggles), (person, wears, shoe), (person, wears, vest), (person, wears, glove)].\n',
                'answer_kg': '1)首先让我们分析图片中的场景，图中看起来是一个包装车间，工人们正在将原料或产品打包，车间中略微有一些凌乱。\n2)接下来让我们分析哪些规则知识有用，图中是一个包装车间，工人需要只需穿戴一些简单的衣服，因此这些知识三元组是有用的：(person, wears, clothing)。\n3)结合上述图片和知识，我们并没有发现工人们明显的违规行为或者防护装备缺失。\n因此结果是：\nD',
                'answer_no_kg': '首先让我们分析图片中的场景，图中看起来是一个包装车间，工人们正在将原料或产品打包，车间中略微有一些凌乱，我们并没有发现工人们明显的违规行为或者防护装备缺失。\n因此结果是：\nD',
                'result': 'D'
            },
            'text3': {
                'box': '目标检测：{person_1: [0.232, 0.861, 0.368, 0.997], forklift_1: [0.438, 0.0, 0.938, 0.307], person_2: [0.78, 0.861, 0.948, 0.997], goggles_1: [0.236, 0.92, 0.262, 0.957], person_3: [0.398, 0.829, 0.514, 0.997], person_4: [0.966, 0.907, 0.998, 0.997], person_5: [0.592, 0.872, 0.762, 0.997], person_6: [0.474, 0.843, 0.592, 0.995]}.\n\n',
                'sg': '场景关系: [(person_3, near, person_6), (person_6, near, person_3)]',
                'kg': '知识图谱规则: [(person, near, object)].\n',
                'answer_kg': '1)首先让我们分析图片中的场景，图中看起来是一个货轮，上面有很多集装箱。\n2)接下来让我们分析哪些规则知识有用，由于图中与工业无关，因此没有规则知识的约束。\n3)结合上述图片和知识，我们认为这一场景与工业无关，并且也没有发现工人们明显的违规行为或者防护装备缺失。\n因此结果是：D',
                'answer_no_kg': '首先让我们分析图片中的场景，图中看起来是一个货轮，上面有很多集装箱，我们认为这一场景与工业无关，并且也没有发现工人们明显的违规行为或者防护装备缺失。\n因此结果是：\nD',
                'result': 'D'
            },
            'text4': {
                'box': '目标检测：{person_1: [0.238, 0.099, 0.613, 0.676], person_2: [0.112, 0.098, 0.943, 0.886], helmet_1: [0.27, 0.094, 0.42, 0.231], glove_1: [0.454, 0.547, 0.557, 0.639], helmet_2: [0.107, 0.142, 0.284, 0.339], goggles_1: [0.299, 0.204, 0.408, 0.272], vest_1: [0.142, 0.298, 0.399, 0.697], glove_2: [0.008, 0.542, 0.094, 0.719], shoe_1: [0.836, 0.785, 0.958, 0.89], forklift_1: [0.65, -0.003, 1.006, 0.841]}.',
                'sg': '场景关系: [(person_1, wears, glove_1), (person_2, wears, helmet_2), (person_2, wears, goggles_1), (person_1, wears, vest_1), (person_2, wears, glove_1), (person_1, wears, glove_2), (person_2, wears, shoe_1), (person_2, wears, forklift_1), (person_2, drives, vest_1)]',
                'kg': '知识图谱规则: [(person, wears, clothing), (employee, wears, goggles), (person, wears, facemask), (workers, wears, goggles), (person, drives, vehicle), (person, drives, carriage), (employees, wears, goggles), (you, wears, goggles), (person, wears, device), (person, wears, protection), (person, wears, suit), (person, wears, helmet), (person, wears, goggles), (person, wears, shoe), (person, wears, vest), (person, wears, glove), (person, drives, forklift), (person, drives, truck), (person, drives, crane)]',
                'answer_kg': '1)首先让我们分析图片中的场景，图中看起来是某个仓库或者车间，其中有两个戴着安全帽，身穿反光背心的工人，旁边有一辆叉车。\n2)接下来让我们分析哪些规则知识有用，由于这是一个比较普通的车间或仓库，因此这些三元组可能是有用的：(person, wears, protection), (person, wears, suit), (person, wears, helmet)。\n3)结合上述图片和知识，我们发现工人和叉车之间的距离过于靠近，并且似乎叉车压在了工人的腿上，这是非常危险的，看起来事故已经发生，工人已经受伤。\n因此结果是：\nC',
                'answer_no_kg': '首先让我们分析图片中的场景，图中看起来是某个仓库或者车间，其中有两个戴着安全帽，身穿反光背心的工人，旁边有一辆叉车，我们发现工人和叉车之间的距离过于靠近，并且似乎叉车压在了工人的腿上，这是非常危险的，看起来事故已经发生，工人已经受伤。\n因此结果是：\nA',
                'result': 'A'
            }
        }
        messages = []
        for i in [1,2,4]:
            text_key = f'text{i}'
            current_text = ''

            if use_box:
                current_text += example_texts[text_key]['box']
            
            if use_sg:
                current_text += example_texts[text_key]['sg']

            if use_kg:
                current_text += example_texts[text_key]['kg']
                answer = f"{{\"answer\": \"{example_texts[text_key]['answer_kg']}\", \"result\": \"{example_texts[text_key]['result']}\"}}"
                # answer = example_texts[text_key]['answer_kg']
            else:
                answer = f"{{\"answer\": \"{example_texts[text_key]['answer_no_kg']}\", \"result\": \"{example_texts[text_key]['result']}\"}}"
                # answer = example_texts[text_key]['answer_no_kg']

            if not current_text:
                current_text = '仅基于图像分析'
                
            messages.extend([
                {
                    "role": "user",
                    "content": [{"type": "text", "text": instruct(current_text)}]
                },
                {
                    "role": "assissant",
                    "content": [{"type": "text", "text": answer}]
                }
            ])
        return messages
