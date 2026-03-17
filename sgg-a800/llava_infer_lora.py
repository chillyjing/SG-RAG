import argparse
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torchvision.transforms as T
from models import build_model
import os
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig, AutoModel, AutoTokenizer, Qwen2VLForConditionalGeneration
from kge.mymodel import KGEModel
from kge.utils import query_triples, get_mappings
from torchvision.ops import box_iou
from peft import PeftModel
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import time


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
    return parser


def build_kgemodel(args):
    assert args.kgemodel in ['ica', 'sattle-twomult', 'sattle-tucker']
    model_path = os.path.join(args.kgemodel_path, args.kge_set)
    model_params = os.path.join(model_path, f'{args.kgemodel}_model.pth')
    model_config = os.path.join(model_path, f'{args.kgemodel}_params.json')
    model = KGEModel(model_params=model_params, model_config=model_config)
    return model


def find(parent, i):
    # 查找根节点，并查集
    if parent[i] == i: # 找到了根节点
        return i
    else: # 查找上一级节点
        return find(parent, parent[i])
    

def union(parent, rank, x, y):
    # 合并x和y节点，谁是父节点取决于谁的rank大，这样避免树过长
    xroot = find(parent, x)
    yroot = find(parent, y)
    if xroot != yroot:
        if rank[xroot] < rank[yroot]:
            parent[xroot] = yroot
        elif rank[xroot] > rank[yroot]:
            parent[yroot] = xroot
        else:
            parent[yroot] = xroot
            rank[xroot] += 1


def process_sg(subs, objs, sub_boxes, obj_boxes, limit=0.75):
    n = 2 * len(subs)
    parent = list(range(n))
    rank = [0] * n

    entities = subs + objs
    boxes = torch.concat((sub_boxes, obj_boxes), dim=0)
    iou = box_iou(boxes, boxes)
    for i in range(len(entities)):
        for j in range(i + 1, len(entities)):
            if entities[i] == entities[j]:
                if iou[i, j] >= limit:
                    union(parent, rank, i, j)

    # 查找所有父节点
    clusters = {}
    for i in range(n):
        root = find(parent, i)

        if root in clusters:
            clusters[root].append(i)
        else:
            clusters[root] = [i]

    general_boxes = {}
    _entities = [''] * n
    count = {}
    for k, v in clusters.items():
        box = boxes[v].mean(dim=0)
        entity = entities[k] 

        if entity in count.keys():
            count[entity] += 1
        else:
            count[entity] = 1
        entity = entity + '_' + str(count[entity])

        for i in v:
            
            _entities[i] = entity
            general_boxes[entity] = [round(x, 3) for x in box.tolist()]
    
    _subs = _entities[: n//2]
    _objs = _entities[n//2 + 1:]

    return _subs, _objs, general_boxes
        

def main(args):

    transform = T.Compose([
        T.Resize(512),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    # for output bounding box post-processing
    def box_cxcywh_to_xyxy(x):
        x_c, y_c, w, h = x.unbind(1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
             (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=1)

    def rescale_bboxes(out_bbox, size):
        img_w, img_h = size
        b = box_cxcywh_to_xyxy(out_bbox)
        b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=args.device)
        return b

    # VG classes
    tags = ['glove', 'goggles', 'helmet', 'mask', 'shoe', 'suit', 'vest', 'forklift', 'person', 'chair', 'truck', 'package', 'crane',
             'shovel', 'container', 'tool', 'bin', 'elevator', 'barefoot', 'barehands'] # 'stool', 'scaffold'
    CLASSES = ['N/A'] + tags
    REL_CLASSES = ['__background__', 'wears', 'holds', 'drives', 'using', 'looking at', 'near', 'on', 'above', 'under', 'behind', 'part of']

    model, _, _ = build_model(args)
    model.to(args.device)
    ckpt = torch.load(args.resume)
    model.load_state_dict(ckpt['model'])
    model.eval()

    img_path = args.img_path
    im = Image.open(img_path)

    # mean-std normalize the input image (batch-size: 1)
    img = transform(im.convert('RGB')).unsqueeze(0).to(args.device)

    # propagate through the model
    outputs = model(img)

    # keep only predictions with 0.+ confidence
    probas = outputs['rel_logits'].softmax(-1)[0, :, :-1]
    probas_sub = outputs['sub_logits'].softmax(-1)[0, :, :-1]
    probas_obj = outputs['obj_logits'].softmax(-1)[0, :, :-1]
    keep = torch.logical_and(probas.max(-1).values > 0.3, torch.logical_and(probas_sub.max(-1).values > 0.3,
                                                                            probas_obj.max(-1).values > 0.3))

    # convert boxes from [0; 1] to image scales
    sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][0, keep], im.size)
    obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][0, keep], im.size)

    topk = 10
    keep_queries = torch.nonzero(keep, as_tuple=True)[0]
    indices = torch.argsort(-probas[keep_queries].max(-1)[0] * probas_sub[keep_queries].max(-1)[0] * probas_obj[keep_queries].max(-1)[0])[:topk]
    keep_queries = keep_queries[indices]

    subs = [CLASSES[i] for i in probas_sub[keep_queries.tolist()].argmax(-1)]
    objs = [CLASSES[i] for i in probas_obj[keep_queries.tolist()].argmax(-1)]
    rels = [REL_CLASSES[i] for i in probas[keep_queries.tolist()].argmax(-1)]

    hw = torch.tensor([im.width, im.height, im.width, im.height]).to('cuda')
    sub_boxes = sub_bboxes_scaled[indices.tolist(), :] / hw
    obj_boxes = obj_bboxes_scaled[indices.tolist(), :] / hw

    _subs, _objs, general_boxes = process_sg(subs, objs, sub_boxes, obj_boxes)

    entities2ids, rels2ids, ids2entities, ids2rels = get_mappings(
            ['./kge/data/id/' + 'train.txt']
        )

    kge_model = build_kgemodel(args)
    # TODO get knowledge and context
    entities = set(subs + objs)
    result = []
    for x in entities:
        result += kge_model.query(x,  entity_list=list(entities2ids.keys()), topk=20, threshold=0.8)
    triples = query_triples(result, './kge/data/id/train.txt', rels=rels)
    triples = [', '.join(triple) for triple in triples]
    triples = '(' + '), ('.join(triples) + ')'

    context = ', '.join([f'({sub}, {rel}, {obj})'for sub, obj, rel in zip(_subs, _objs, rels) if sub != obj])
    box_context = ', '.join([f'{k}: {v}' for k, v in general_boxes.items()])
    
    # Please return the triples of knowledge graph and scene graph that you\'ve used to get this answer. If some triples have similar meaning, you only need to return one of them.
    text = f'''Give possible hazards in the image about industrial scene.
            Knowledge Graph about Rules: {triples}.
            Bounding Boxes: {box_context}.
            Scene Graph: {context}
            '''
    
    conversation = [
        {
        "role": "user",
        "content": [  
            {"type": "image"},
            {"type": "text", "text": text + '请使用中文回答。'}, 
            ],
        },

        # {
        # "role": "assistant",
        # "content": [  
        #     {"type": "text", "text": 'True\nThere is harzard here, since the man holding the box is going to fall down.'}, 
        #     ],
        # },

        # {
        # "role": "user",
        # "content": [  
        #     {"type": "text", "text": 'Can you give some ideas about how to avoid hazards here?'}, 
        #     ],
        # }

    ]
    
    

    infer_mode = 'qwen'
    if infer_mode == 'cpm':
        model_name = "/hdd1/checkpoints/openbmb/MiniCPM-V-2_6"
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        lmm_model = LLM(model_name, dtype=torch.bfloat16, trust_remote_code=True, max_model_len=1024)#, enable_lora=True)
        stop_tokens = ['<|im_end|>', '<|endoftext|>']
        stop_token_ids = [tokenizer.convert_tokens_to_ids(i) for i in stop_tokens]
        sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=512, stop_token_ids=stop_token_ids)

        outputs = lmm_model.generate(
        {"prompt": prompt, "multi_modal_data": {"image": im}},
        sampling_params,
        # lora_request=LoRARequest("lmm_instruct", 1, './lora_model')
    )
        print(outputs[0].outputs[0].text)
        # inputs = processor(prompt, im, return_tensors="pt").to("cuda:0")

        # # autoregressively complete prompt
        # output = lmm_model.generate(**inputs, max_new_tokens=100)
        
        # print(processor.decode(output[0], skip_special_tokens=True))
    elif infer_mode == 'qwen':
        model_name = "/hdd1/checkpoints/Qwen/Qwen2-VL-7B-Instruct"
        lmm_model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
        processor = AutoProcessor.from_pretrained(model_name)
        text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = processor(
            text=text_prompt, images=im, padding=True, return_tensors="pt"
        )
        inputs = inputs.to("cuda")
        output_ids = lmm_model.generate(**inputs, max_new_tokens=512)[0]
        generated_ids = output_ids[len(inputs.input_ids[0]) :]
        output_text = processor.decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        print(output_text)

    else:
        model_name = "/hdd1/checkpoints/llava-hf/llava-v1.6-mistral-7b-hf"
        processor = AutoProcessor.from_pretrained(model_name)
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            )
        lmm_model = LlavaNextForConditionalGeneration.from_pretrained(model_name, quantization_config=config)
        lmm_model = PeftModel.from_pretrained(lmm_model, './lora_model')
        t1 = time.time()
        lmm_model.disable_adapter_layers() # enable_adapter_layers()
        lmm_model.eval()

        inputs = processor(prompt, im, return_tensors="pt").to("cuda:0")
        # autoregressively complete prompt
        output = lmm_model.generate(**inputs, max_new_tokens=512)
        t2 = time.time()
        print(processor.decode(output[0], skip_special_tokens=True))
        print(t2-t1)




if __name__ == '__main__':
    parser = argparse.ArgumentParser('RelTR inference', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)

