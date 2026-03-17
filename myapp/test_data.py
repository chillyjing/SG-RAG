import json
import os
from pycocotools.coco import COCO
import random
from tqdm import tqdm
from industry_hazard.utils import IndustryHazardAgent, LocalSceneGraphProvider
from industry_hazard.infer_class import SGGInfer
from PIL import Image
import time


img_folder = '/home/wjw/industry_datasets/all_imgs/'
anna_path = '/home/wjw/industry_datasets/captions_remix/' # captions_fixed2
model_name = "/hdd1/checkpoints/Qwen/Qwen2.5-VL-7B-Instruct"
language = 'cn'

CLASSES = ['N/A', 'glove', 'goggles', 'helmet', 'mask', 'shoe', 'suit', 'vest', 'forklift', 'person', 'chair', 'truck', 'package', 'crane', 'shovel', 'container', 'tool', 'bin', 'elevator', 'barefoot', 'barehand']
REL_CLASSES = ['__background__', 'wears', 'holds', 'drives', 'using', 'looking at', 'near', 'on', 'above', 'under', 'behind', 'part of']

data_set = "test"
coco = COCO(anna_path+f'{data_set}.json')
name2id = {}
for k, v in coco.imgs.items():
    name2id[v['file_name']] = k

random.seed(42)

# with open('human_label.json') as f:
#     labeled_data = json.load(f)
# random_keys = list(labeled_data.keys())
random_keys = random.sample(list(name2id.keys()), 5)

all_data = []

def analyze_with_config(agent: IndustryHazardAgent, image_path, scene_info):
    """使用特定配置的agent进行分析"""
    try:
        # 保存原始场景信息
        original_scene_info = scene_info.copy()
        
        # 根据agent的配置过滤场景信息
        filtered_scene_info = {}
        if agent.use_box:
            filtered_scene_info['general_boxes'] = original_scene_info['general_boxes']
        if agent.use_sg:
            filtered_scene_info['sg_triples'] = original_scene_info['sg_triples']
        if agent.use_kg:
            filtered_scene_info['kg_triples'] = original_scene_info['kg_triples']
        
        # 进行分析
        result = agent.analyze(image_path, scene_info=scene_info)
        return result
        
    except Exception as e:
        return f"分析错误: {str(e)}"

# 创建6种不同配置的agent
configs = [
    {"use_box": True, "use_sg": True, "use_kg": True, "name": "全部信息"},
    {"use_box": True, "use_sg": False, "use_kg": True, "name": "仅KG和Box"},
    {"use_box": False, "use_sg": False, "use_kg": True, "name": "仅KG"},
    {"use_box": True, "use_sg": True, "use_kg": False, "name": "仅SG和Box"},
    {"use_box": True, "use_sg": False, "use_kg": False, "name": "仅Box"},
    {"use_box": False, "use_sg": False, "use_kg": False, "name": "无信息"}
]

sgg_model = LocalSceneGraphProvider(SGGInfer())
agents = [
    IndustryHazardAgent(
        model=model_name,
        use_box=config["use_box"],
        use_sg=config["use_sg"],
        use_kg=config["use_kg"],
        validation_times=5,  # 设置验证次数
        confidence_threshold=0.5, 
        scene_graph_provider=sgg_model
    ) for config in configs
]

# 禁用流式输出的回调函数
def dummy_callback(*args, **kwargs):
    pass

times = [[0]*5 for _ in range(6)]
for num in tqdm(range(10), ncols=100): # len(random_keys)
    # 测试OpenAI服务器连接
    max_retries = 3
    retry_count = 0
    flag = True
    while retry_count < max_retries:
        try:
            # 尝试一个简单的API调用来测试连接
            response = agents[0].client.chat.completions.create(
                model=agents[0].model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5
            )
            flag = True
            break
        except Exception as e:
            flag = False
            retry_count += 1
            print(f"OpenAI服务器连接测试失败 {retry_count}/{max_retries}: {str(e)}")
            if retry_count == max_retries:
                print("OpenAI服务器连接不稳定,结束测试，当前数据为：", num)    
            time.sleep(5)
    if not flag:
        break

    file_name = random_keys[num]
    image_id = name2id[file_name]
    
    # 构建场景信息
    image_path = os.path.join(img_folder, file_name)
    
    # 打开图像
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"无法打开图像 {file_name}: {str(e)}")
        continue

    scene_info = sgg_model.get_scene_information(image_path)
    
    # 使用不同配置的agent进行分析
    answers = []
    results = []
    histories = []
    
    for i, agent in enumerate(agents):
        agent.history = []
        try:
            # 使用dummy_callback防止流式输出
            t0 = time.time()
            agent_result, _ = analyze_with_config(agent, image, scene_info)
            if isinstance(agent_result, dict):
                answers.append({'value': agent_result.get('answer', '分析失败')} )
                # 从result中提取安全等级结果
                results.append(agent_result.get('result', 'N/A'))
            else:
                answers.append({'value': '分析失败'} )
                # 从result中提取安全等级结果
                results.append('N/A')
                print(f'图像 {file_name}, 配置 {configs[i]["name"]} 分析失败: {agent_result}')
            t1 = time.time()
            times[i][0] += t1 - t0
            for k in range(1, 5):
                times[i][k] += agent_result['time'][k-1]
            histories.append(agent.history)
        except Exception as e:
            answers.append({'value': f'分析错误: {str(e)}'} )
            results.append('ERROR')
            print(f'图像 {file_name}, 配置 {configs[i]["name"]} 发生错误: {str(e)}')

    data = {
        'image': f'http://127.0.0.1:3000/{os.path.join("industry_datasets/all_imgs", file_name)}',
        'file_name': file_name,
        'boxes': scene_info['general_boxes'],
        'kg': scene_info['kg_triples'],
        'sg': scene_info['sg_triples'],
        'answer': answers,  # 六种配置的分析结果
        'result': results,   # 六种配置的安全等级
        'history': histories
    }
    all_data.append(data)
    # if (num+1) % 10 == 0:
    #     with open(f'output_{data_set}_text_kg_tmp.json', 'w', encoding='utf-8') as f:
    #         json.dump(all_data, f, ensure_ascii=False, indent=2)
    time.sleep(1)

# # 保存结果
# with open(f'output_{data_set}_text_kg_last.json', 'w', encoding='utf-8') as f:
#     json.dump(all_data, f, ensure_ascii=False, indent=2)
print(times)