from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
import torch
import json
from PIL import Image
import os
from pycocotools.coco import COCO
import random
from kge.mymodel import KGEModel
from kge.utils import query_triples, get_mappings
from collections import defaultdict
import requests
from tqdm import tqdm
import csv

# TODO Load dataset and choose/label 1.5k data

img_folder = '/home/wjw/industry_datasets/all_imgs/'
anna_path = '/home/wjw/industry_datasets/captions_fixed2/'
model_name = "/hdd1/checkpoints/Qwen/Qwen2-VL-7B-Instruct"
language = 'cn'

CLASSES = ['N/A', 'glove', 'goggles', 'helmet', 'mask', 'shoe', 'suit', 'vest', 'forklift', 'person', 'chair', 'truck', 'package', 'crane',
             'shovel', 'container', 'tool', 'bin', 'elevator', 'barefoot', 'barehands']
REL_CLASSES = ['__background__', 'wears', 'holds', 'drives', 'using', 'looking at', 'near', 'on', 'above', 'under', 'behind', 'part of']


# prepare kge model without args
def build_kgemodel(model_name='ica', model_path='./kge/pth/', mode_set='id'):
    model_path = os.path.join(model_path, mode_set)
    model_params = os.path.join(model_path, f'{model_name}_model.pth')
    model_config = os.path.join(model_path, f'{model_name}_params.json')
    model = KGEModel(model_params=model_params, model_config=model_config)
    return model
kge_model = build_kgemodel()
entities2ids, _, _, _ = get_mappings(
            ['./kge/data/id/' + 'train.txt']
        )

coco = COCO(anna_path+'train.json')
name2id = {}
for k, v in coco.imgs.items():
    name2id[v['file_name']] = k

ans = []

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    )


lmm_model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, quantization_config=config, device_map="auto")
processor = AutoProcessor.from_pretrained(model_name)

random_keys = random.sample(list(name2id.keys()), 3000)


for file_name in tqdm(random_keys, ncols=100):

    image_id = name2id[file_name]

    annos = coco.imgToAnns[image_id]
    boxes = [x['bbox'] for x in annos]
    labels = [CLASSES[x['category_id']] for x in annos]
    with open(anna_path+'rel.json', 'r') as f:
        b = json.load(f)
    rels = b['train'][str(image_id)]

    # get triples
    result = []
    entities = set(labels)
    for x in entities:
        result += kge_model.query(x,  entity_list=list(entities2ids.keys()), topk=20, threshold=0.8)
    _triples = query_triples(result, './kge/data/id/train.txt', rels=set([REL_CLASSES[x[2]] for x in rels]))
    triples = [', '.join(triple) for triple in _triples]
    triples = '(' + '), ('.join(triples) + ')'
    

    img = Image.open(os.path.join(img_folder, file_name))

    # 对labels做标号
    count = defaultdict(int)
    for i, label in enumerate(labels):
        count[label] += 1
        labels[i] = label + f'_{count[label]}'

    context = ', '.join([f'({labels[sub]}, {REL_CLASSES[rel]}, {labels[obj]})' for (sub, obj, rel) in rels])
    label_boxes = [{'label':label, 'x': box[0], 'y':box[1], 'width':box[2], 'height':box[3] } for label, box in zip(labels, boxes)]

    # 归一化， 转化为xyxy，同时只保留3位小数
    boxes = [[round(box[0]/img.width, 3), round(box[1]/img.height, 3), round((box[0]+box[2])/img.width, 3), round((box[1]+box[3])/img.height, 3)] for box in boxes]
    box_context = ', '.join([f'{label}: {box}' for label, box in zip(labels, boxes)])

    if img.height > 1080 or img.width > 1920:
        img.thumbnail((1920, 1080))
    
    if language == 'cn':
        instruct = '给出图片中存在的所有关于工业场景的安全隐患或危险。'
        text = f'可能相关的规则知识: {triples}.\n目标框: {box_context}.\n场景图: {context}'
    else:
        instruct = 'Give possible hazards in the image about industrial scene.'
        text = f'Knowledge Graph about Rules: {triples}.\nBounding Boxes: {box_context}.\nScene Graph: {context}'
    
    conversation = [
            {
            "role": "user",
            "content": [  
                {"type": "image"},
                {"type": "text", "text": instruct + '\n' + text}, 
                ],
            },
        ]
    
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(
            text=prompt, images=img, padding=True, return_tensors="pt"
        )
    inputs = inputs.to("cuda")
    output_ids = lmm_model.generate(**inputs, max_new_tokens=512)[0]
    generated_ids = output_ids[len(inputs.input_ids[0]) :]
    output_text = processor.decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )
    output_text = output_text.split('\n\n')
        
    
    # TODO 生成候选
    data = {'image': f'http://127.0.0.1:3000/{os.path.join("industry_datasets/all_imgs", file_name)}',
            'file_name': file_name,
            'instruct': instruct,
            'text': text,
            'boxes': label_boxes,
            'kg': _triples, 
            'sg': [(labels[sub], REL_CLASSES[rel], labels[obj]) for (sub, obj, rel) in rels],
            'answer': [{'value': x} for x in output_text]
            }
    ans.append(data)


csv_file = f'output_{language}.csv'
with open(csv_file, mode='w', newline='', encoding='utf-8') as file:
    # 创建一个 csv.writer 对象
    writer = csv.writer(file)

    # 写入标题行，即字典的键
    headers = ans[0].keys()
    writer.writerow(headers)

    # 遍历数据列表，写入每一行
    for data in ans:
        writer.writerow(data.values())

    # You need to run: cd ~ && http-server -p 3000 --cors
    
#     task = {
#         'data': {
#             'image': f'http://localhost:8000/{file_name}',
#             'file_name': file_name,
#             'text': text
#         }
#     }

#270
