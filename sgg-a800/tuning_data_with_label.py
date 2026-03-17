from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
import torch
from PIL import Image
import json
import os
from tqdm import tqdm

file_path = './tuning_data.json'
img_folder = '/home/wjw/industry_datasets/all_imgs/'
model_name = "/hdd1/checkpoints/llava-hf/llava-v1.6-mistral-7b-hf"
with open(file_path, 'r') as f:
    data = json.load(f)


processor = LlavaNextProcessor.from_pretrained(model_name)
model = LlavaNextForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True, load_in_4bit=True)


def fill_conversation(text, label, answer):
    conversation = [
            {
            "role": "user",
            "content": [  
                {"type": "text", "text": text}, 
                {"type": "image"},
                ],
            },{
            "role": "assistant",
            "content": [  
                {"type": "text", "text": label}, 
                ],
            }
        ]
    if answer == 'True':
        conversation.append(
            {
            "role": "user",
            "content": [  
                {"type": "text", "text": 'So, how to avoid the hazard in this picture immediately?'}, 
                ],
            }
        )
    return conversation

for x in tqdm(data):
    img = Image.open(os.path.join(img_folder, x['file_name']))
        

    answer = x['ModelResult']
    if answer == 'True':
        label = 'True\nReason: ' + x['ModelAnswer']
    elif answer == 'False':
        continue
        label = 'False\nThere is no visible harzard.'
    else:
        continue
        label = 'None\nThis picture is not about industry at all.'


    conversation = fill_conversation(x['text'], label, answer)
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(prompt, img, return_tensors="pt").to("cuda:0")
    output = model.generate(**inputs, max_new_tokens=500)
    result = processor.decode(output[0], skip_special_tokens=True)
    x['text2'] = result[len(prompt)-len('<image>') + 2:]

with open('./tuning_data_add.json', 'w') as f:
    json.dump(data, f)


