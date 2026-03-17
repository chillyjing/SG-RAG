import json
import torch
import torch.nn as nn
import os
from torch.utils.data import Dataset, DataLoader
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from tqdm import tqdm
import copy
import collections
import random

# tuning_data:
'''
    text: question
    ModelResult: True or False or None
    ModelAnswer: Only exit when true
'''
random.seed = 42
dataset_path = './tuning_data.json'
img_folder = '/home/wjw/industry_datasets/all_imgs/'
model_name = "/hdd1/checkpoints/llava-hf/llava-v1.6-mistral-7b-hf"
processor = LlavaNextProcessor.from_pretrained(model_name)

class MyDataset(Dataset):
    def __init__(self, file_path, img_folder):
        with open(file_path, 'r') as f:
            data = json.load(f)
        ans = collections.defaultdict(list)

        for x in data:
            ans[x['ModelResult']].append(x)
        
        self.data = ans['True'] + random.sample(ans['False'], int(1.5 * len(ans['True']))) + random.sample(ans['None'], len(ans['True']))
        random.shuffle(self.data)

        self.img_folder = img_folder
    
    def conversation(self, text, answer):
        return [
            {
            "role": "user",
            "content": [  
                {"type": "text", "text": text}, 
                {"type": "image"},
                ],
            },
            {
            "role": "assistant",
            "content": [  
                {"type": "text", "text": answer}, 
                ],
            },
        ]

    def __len__(self):
        return len(self.data)  # 返回数据集的大小

    def __getitem__(self, idx):
        # 根据索引返回一个样本和标签
        img = Image.open(os.path.join(self.img_folder, self.data[idx]['file_name']))
        

        label = self.data[idx]['ModelResult']
        if label == 'True':
            label += '\nReason: ' + self.data[idx]['ModelAnswer']
        elif label == 'False':
            label += '\nThere is no visible harzard.'
        else:
            label += '\nThis picture is not about industry at all.'


        conversation = self.conversation(self.data[idx]['text'], label)
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        # input = self.processor(text=prompt, images=img, return_tensors='pt', padding='max_length', max_length=512, truncation=True)

        # for k, v in input.items():
        #     input[k] = v.squeeze(0)
        # label = copy.deepcopy(input['input_ids'])
        # input['labels'] = label
        return {'text': prompt, 'images': img}
    
def custom_collate_fn(batch):
    # 假设每个 batch 是一个字典的列表
    text = [sample['text'] for sample in batch]
    img = [sample['images'] for sample in batch]
    batch_input = processor(text=text, images=img, padding=True, return_tensors="pt")
    batch_input['labels'] = copy.deepcopy(batch_input['input_ids'])
    return batch_input
    

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = LlavaNextForConditionalGeneration.from_pretrained(model_name, quantization_config=config)

peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8,
                          lora_alpha=32, lora_dropout=0.1, target_modules=r'language_model[\S]*\.q?k?v?o?_proj')
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

dataset = MyDataset(dataset_path, img_folder)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=custom_collate_fn)


device = 'cuda' if torch.cuda.is_available() else 'cpu'

model.train()
num_epochs = 3
# criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)


for epoch in range(num_epochs):
    running_loss = 0.0
    with tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=True, ncols=100) as pbar:
        for inputs in pbar:
            inputs.to(device)
            optimizer.zero_grad()
            outputs = model(**inputs)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item()) 

    avg_loss = running_loss / len(dataloader)
    print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')

model.save_pretrained("./lora_model")

# TODO 应该在这一基础上，要求模型继续输出原因，增加token数目，提高训练效果？



