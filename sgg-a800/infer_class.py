import argparse
from PIL import Image
import torch
import torchvision.transforms as T
from models import build_model
import os
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig, Qwen2VLForConditionalGeneration, TextIteratorStreamer
from kge.mymodel import KGEModel
from kge.utils import query_triples, get_mappings
from torchvision.ops import box_iou, box_convert
from peft import PeftModel
from threading import Thread
import cv2
from typing import List, Optional, Union
from supervision.detection.core import Detections
from supervision.draw.color import Color, ColorPalette
import numpy as np
from collections import defaultdict

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--dataset', default='id')

    # image path
    parser.add_argument('--img_path', type=str, default='image.png',
                        help="Path of the test image")

    # * Backbone
    parser.add_argument('--backbone', default='resnet50', type=str,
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

    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--resume', default='checkpoint_id.pth', help='resume from checkpoint')
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_iou_threshold', default=0.7, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--rel_loss_coef', default=1, type=float)
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")


    # distributed training parameters
    parser.add_argument('--return_interm_layers', action='store_true',
                        help="Return the fpn if there is the tag")
    
    # kge parameters
    parser.add_argument('--kge_set', default='id', type=str)
    parser.add_argument('--kgemodel', default='ica', type=str)
    parser.add_argument('--kgemodel_path', default='./kge/pth/', type=str)
    parser.add_argument('--vmamba_backbone', default='/home/wjw/RelTR/models/vmamba/vssm1_tiny_0230s_ckpt_epoch_264.pth', type=str)
    parser.add_argument('--vmamba_config', default='/home/wjw/RelTR/models/vmamba/classification/configs/vssm/vmambav2v_tiny_224.yaml', type=str)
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

def rescale_bboxes(out_bbox, size, device):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=device)
    return b

def annotate(image_source: Image, boxes: torch.Tensor, phrases: List[str]) -> np.ndarray:
    image_source = np.asarray(image_source)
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


class SGGInfer(object):
    def __init__(self, infer_model='qwen') -> None:
        parser = argparse.ArgumentParser('RelTR inference', parents=[get_args_parser()])
        self.args = parser.parse_args()
        self.args.vmamba_backbone = None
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
            ['./kge/data/id/' + 'train.txt']
        )
        self.infer_model = infer_model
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

        # lmm model
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            )
        if self.infer_model == 'qwen':
            model_name = "/hdd1/checkpoints/Qwen/Qwen2-VL-7B-Instruct"
            self.lmm_model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, quantization_config=config, device_map="auto")
            self.processor = AutoProcessor.from_pretrained(model_name)
        elif self.infer_model == 'llava':
            model_name = "/hdd1/checkpoints/llava-hf/llava-v1.6-mistral-7b-hf"
            lmm_model = LlavaNextForConditionalGeneration.from_pretrained(model_name, quantization_config=config, device_map="auto")
            self.lmm_model = PeftModel.from_pretrained(lmm_model, './lora_model')
            # lmm_model.disable_adapter_layers() # enable_adapter_layers()
        self.lmm_model.eval()

    def load_img(self, img_path):
        im = Image.open(img_path) 
        return im
    
    def get_sg(self, im):
        # mean-std normalize the input image (batch-size: 1)
        img = self.transform(im.convert('RGB')).unsqueeze(0).to(self.device)
        outputs = self.model(img)

        # keep only predictions with 0.+ confidence
        probas = outputs['rel_logits'].softmax(-1)[0, :, :-1]
        probas_sub = outputs['sub_logits'].softmax(-1)[0, :, :-1]
        probas_obj = outputs['obj_logits'].softmax(-1)[0, :, :-1]
        keep = torch.logical_and(probas.max(-1).values > 0.3, torch.logical_and(probas_sub.max(-1).values > 0.3,
                                                                                probas_obj.max(-1).values > 0.3))
        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][0, keep], im.size, self.device)
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][0, keep], im.size, self.device)

        topk = 10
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

    def get_kg(self, sg):
        subs, objs, rels = sg
        # TODO get knowledge and context
        entities = set(subs + objs)
        result = []
        for x in entities:
            result += self.kge_model.query(x,  entity_list=list(self.entities2ids.keys()), topk=20, threshold=0.8)
        triples = query_triples(result, './kge/data/id/train.txt', rels=rels)
        return triples
    
    def text_process(self, sg, sg_box, kg):
        # parse
        subs, objs, rels = sg
        sub_boxes, obj_boxes = sg_box
        triples = kg

        _subs, _objs, general_boxes = process_sg(subs, objs, sub_boxes, obj_boxes)
        context = ', '.join([f'({sub}, {rel}, {obj})'for sub, obj, rel in zip(_subs, _objs, rels) if sub != obj])
        box_context = ', '.join([f'{k}: {v}' for k, v in general_boxes.items()])
        
        triples = [', '.join(triple) for triple in triples]
        triples = '(' + '), ('.join(triples) + ')'

        text = f'''Give possible hazards in the image about industrial scene.
            Knowledge Graph about Rules: {triples}.
            Bounding Boxes: {box_context}.
            Scene Graph: {context},
            用中文回答
            '''
        conversation = [
            {
            "role": "user",
            "content": [  
                {"type": "image"},
                {"type": "text", "text": text}, 
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)

        return prompt, conversation, general_boxes
    
    def infer(self, img_path, sg=None, sg_box=None, kg=None):
        im = self.load_img(img_path)
        if sg is None or sg_box is None:
            sg, sg_box = self.get_sg(im)

        
        if kg is None:
            kg = self.get_kg(sg)
        prompt, _, general_boxes = self.text_process(sg, sg_box, kg)

        # TODO boxes xyxy/xywh?
        annotated_frame = annotate(image_source=im, boxes=torch.tensor(list(general_boxes.values())), phrases=list(general_boxes.keys()))
        cv2.imwrite("annotated_image.jpg", annotated_frame)
        inputs = self.processor(
            text=prompt, images=im, padding=True, return_tensors="pt"
        ).to(self.device)

        # streaming
        streamer = TextIteratorStreamer(
            self.processor.tokenizer,
            skip_prompt=True,
            timeout=5.0,
        )
        generation_args = {"max_new_tokens": 512,
                            "streamer": streamer,
                            "do_sample": True}
        generation_args.update(inputs)

        thread = Thread(
            target=self.lmm_model.generate,
            kwargs=generation_args,
        )
        thread.start()
        
        acc_text = ""
        for text_token in streamer:
            yield text_token
            # acc_text += text_token
            # if acc_text.endswith('<|im_end|>'):
            #     acc_text = acc_text[:-10]
            
        thread.join()
    
    def generate(self, history):
        pass



model = SGGInfer('qwen')
generator = model.infer('./image.png')
for value in generator:
    if value != '<|im_end|>':
        print(value, end='', flush=True)

