import os
import requests
import json
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, TypedDict, Tuple
import base64
import logging
from dataclasses import dataclass
from functools import lru_cache
from openai import OpenAI
from PIL import Image
from io import BytesIO
import time
# from .infer_class_langchain import SGGInfer

@dataclass
class SceneTriple:
    subject: str
    predicate: str
    object: str

class BoundingBox(TypedDict):
    bbox_2d: List[float]  # [x1, y1, x2, y2]
    label: str

class SceneGraph(TypedDict):
    bounding_boxes: Dict[str, BoundingBox]
    scene_triples: List[SceneTriple]

class SceneGraphProvider(ABC):
    """场景图和知识图谱提供者的抽象基类"""
    
    @abstractmethod
    def get_scene_information(self, image_path: str) -> Dict[str, Any]:
        """获取场景信息，包括目标框、场景图和知识图谱
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            Dict包含：
            - general_boxes: Dict[str, List[float]] 目标框信息
            - sg_triples: List[Tuple[str, str, str]] 场景图三元组
            - kg_triples: List[Tuple[str, str, str]] 知识图谱三元组
        """
        pass

class LocalSceneGraphProvider(SceneGraphProvider):
    """本地生成场景图的提供者实现"""
    
    def __init__(self, sgg_model=None):
        self.sgg_model = sgg_model
        self.logger = logging.getLogger(__name__)
    
    def get_scene_information(self, image) -> Dict[str, Any]:
        """获取场景信息
        
        Args:
            image: 可以是图像文件路径(str)或PIL.Image对象
            
        Returns:
            Dict: 场景信息
        """
        try:
            # 如果输入是字符串路径，则打开图像
            if isinstance(image, str):
                img = Image.open(image).convert('RGB')
            else:
                # 否则假设它已经是PIL.Image对象
                img = image.convert('RGB') if image.mode != 'RGB' else image
                
            ans = self.sgg_model.infer(img)
            return {
                # 'img': url_for('show_image', filename=ans[0], _external=True),
                'text': ans[1],
                'entities': ans[2],
                
                'general_boxes': ans[3],
                'sg_triples': ans[4],
                'kg_triples': ans[5]
            }
        except Exception as e:
            self.logger.error(f"场景图处理错误: {str(e)}")
            raise RuntimeError(f"获取场景信息失败: {str(e)}")


class IndustryHazardAgent:
    """用于分析车间图像中安全隐患的Agent"""
    
    class ImageAnalysisError(Exception):
        """图像分析相关错误"""
        pass
        
    def __init__(self, 
                 model: str = "/hdd1/checkpoints/Qwen/Qwen2.5-VL-7B-Instruct",
                 openai_api_url: str = "http://192.168.1.160:1453/v1",
                 scene_graph_provider: Optional[SceneGraphProvider] = None,
                 validation_times: int = 3,
                 confidence_threshold: float = 0.5,
                 use_box: bool = True,
                 use_sg: bool = True,
                 use_kg: bool = True):
        """初始化Agent
        
        Args:
            model: 模型路径
            openai_api_url: OpenAI API URL
            scene_graph_provider: 场景图提供者
            validation_times: 验证次数
            confidence_threshold: 结果一致性阈值
            use_box: 是否使用目标检测框信息
            use_sg: 是否使用场景图信息（如果为True，use_box必须为True）
            use_kg: 是否使用知识图谱信息
        """
        self.logger = logging.getLogger(__name__)
        self.model = model
        self.client = OpenAI(base_url=openai_api_url, api_key='1')
        
        # 验证use_sg和use_box的关系
        if use_sg and not use_box:
            self.logger.warning("use_sg=True时use_box必须为True，自动设置use_box=True")
            use_box = True
            
        self.use_box = use_box
        self.use_sg = use_sg
        self.use_kg = use_kg
        
        self.scene_graph_provider = scene_graph_provider
        
        self.history = []
        self.current_image_path = None
        self.validation_times = validation_times
        self.confidence_threshold = confidence_threshold

        self.level ="""
安全标准分类（注意：发生受伤事故时必须选择A，如果不存在明显危险行为或隐患必须选择D）：
- A：事故现场（最高优先级：当场景中出现工人受伤或正在发生事故时，必须选择此级别）
- B：存在危险行为或操作（仅当工人正在进行危险的操作或行为时选择，如：工人过分靠近工作车辆、可能有跌落风险等）
- C：安全防护危险（仅当工人在需要安全防护的场景中未采取必要的安全措施时选择，如：安全帽佩戴不规范或未佩戴、防护手套未正确使用等）
- D：基本安全（不存在明显危险行为或隐患，或者场景本身十分安全，不需要额外防护，如：包装车间内未佩戴安全帽或其它防护装备是可以接受的）
        """
        self.level_map = {
            'A': '事故现场',
            'B': '存在危险行为',
            'C': '安全防护危险',
            'D': '基本安全'
        }

        self._load_knowledge_texts()

    def _load_knowledge_texts(self):
        with open("industry_hazard/test_result.json", "r") as f:
            self.triple_texts = json.load(f)

    def _encode_image(self, image_path: str) -> str:
        """将图像编码为base64字符串"""
        try:
            with open(image_path, 'rb') as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except FileNotFoundError:
            raise self.ImageAnalysisError(f"图像文件不存在: {image_path}")
        except Exception as e:
            raise self.ImageAnalysisError(f"图像编码失败: {str(e)}")
    
    def _encode_image_pil(self, image) -> str:
        """将PIL.Image编码为base64字符串
        
        Args:
            image: PIL.Image 格式的图像
            
        Returns:
            str: base64编码的图像字符串
        """
        try:
            # 将图像转换为JPEG格式的字节流
            img_byte_arr = BytesIO()
            image.save(img_byte_arr, format='JPEG')
            img_byte_arr = img_byte_arr.getvalue()
            
            # 转换为base64
            return base64.b64encode(img_byte_arr).decode('utf-8')
        except Exception as e:
            raise self.ImageAnalysisError(f"图像编码失败: {str(e)}")
    
    def _analyze_image(self, base64_image: str) -> str:
        """使用视觉模型分析图像整体内容"""
        try:
            messages = [
                    {
                        "role": "system", 
                        "content": "你是一个专业的工业安全分析专家，请分析图像中的场景，识别可能的安全隐患。"
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text", 
                                "text": "请详细描述这张车间图像中的场景，包括人员、设备、环境等要素。"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )
            
            if hasattr(response.choices[0], 'message'):
                return response.choices[0].message.content
            else:
                return response.choices[0].text.strip()
                
        except Exception as e:
            raise self.ImageAnalysisError(f"图像分析失败: {str(e)}")
    
    def _analyze_result(self, base64_image: str, image_analysis: str, scene_info_prompt: str, times: int) -> Dict[str, Any]:
        """分析单次结果"""
        try:
            #1. 图像整体分析：{image_analysis}

            def get_prompt(scene_info):
                return f"""
作为工业安全专家，请基于以下信息分析车间图像中的安全隐患：

1. 场景信息：
{scene_info}

请基于以上信息分析可能存在的安全隐患。
分析时请考虑：
    1. 场景中的人员和物体情况
    2. 潜在的安全风险
    3. 规则的违反程度和潜在风险

{self.level}

请返回一个简单的JSON格式结果，answer字段应简明扼要，不要包含复杂的格式或特殊字符。
示例：
{{"answer": "这是一个包装车间，工人不需要过多安全防护，不存在安全隐患。", "result": "D"}}   
"""

            analysis_prompt = get_prompt(scene_info_prompt)
  

            if times == 0:
                self.history.append(f"\n分析问题:\n{analysis_prompt}")

            few_shot = self.scene_graph_provider.sgg_model.few_shot(get_prompt, False, False, False)

            messages = [
                    {
                        "role": "system", 
                        "content": """
你是一个专业的工业安全分析专家，擅长分析车间安全隐患。
请直接返回简单的JSON格式结果，不要使用markdown标记。
分析结果应该简明扼要，避免使用换行符或特殊字符。
返回的结果中应当包含以下内容：
{"answer": "简要的分析说明", "result": "安全等级字母"}
"""
                    },{
                        "role": "user",
                        "content": [
                            {
                                "type": "text", 
                                "text": analysis_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
            ]

            response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=1000
                )
            result = response.choices[0].message.content
            
            self.history.append(f"第{times+1}次分析回答:\n{result}")
            
            try:
                # 预处理响应字符串
                cleaned_result = self._preprocess_json_response(result)
                result_dict = json.loads(cleaned_result)
                return result_dict
            except json.JSONDecodeError as e:
                self.logger.warning(f"第{times+1}次分析结果格式错误: {result}\n错误信息: {str(e)}")
                self.history.append(f"第{times+1}次分析结果格式错误:\n{str(e)}")
                return None
            
        except Exception as e:
            self.logger.error(f"第{times+1}次分析失败: {str(e)}")
            self.history.append(f"第{times+1}次分析失败:\n{str(e)}")
            return None

    def _get_majority_result(self, results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], float]:
        """获取多次分析的多数结果"""
        # 统计每个安全等级的出现次数
        result_counts = {}
        for result in results:
            if isinstance(result, str):
                # 处理JSON字符串
                try:
                    result = json.loads(result)
                except:
                    continue
                    
            safety_level = result.get('result', '')
            if safety_level:
                result_counts[safety_level] = result_counts.get(safety_level, 0) + 1
        
        if not result_counts:
            return None, 0.0
            
        # 获取出现次数最多的结果
        majority_level = max(result_counts.items(), key=lambda x: x[1])
        confidence = majority_level[1] / len(results)
        
        # 找到对应的完整结果
        # majority_result = next(
        #     (r for r in results if isinstance(r, dict) and r.get('result') == majority_level[0]),
        #     results[0]
        # )
        return majority_level[0], confidence

    def _self_revise_result(self, result: Dict[str, Any], scene_info_text: str, image_analysis: str, base64_image: str, all_results: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """对无法得出结论的答案进行拍板"""
        try:
            # 构建所有推理过程部分
            reasoning_process = ""
            if all_results:
                reasoning_parts = []
                for i, res in enumerate(all_results):
                    if isinstance(res, dict):
                        reasoning_parts.append(f"分析 {i+1}:\n安全等级: {res.get('result', 'N/A')}\n分析说明: {res.get('answer', 'N/A')}")
                
                if reasoning_parts:
                    reasoning_process = "2. 所有推理过程：\n" + "\n\n".join(reasoning_parts)
            # 1. 图像描述：{image_analysis}
            
            validation_prompt = f"""
作为工业安全专家，其它专家无法投票达成一致，需要你给出一个最终答案。

{self.level}

原始分析信息：

1. 场景信息：
{scene_info_text}

{reasoning_process}
"""
#             ，示例：
# {{
#     "result": D,
#     "confidence": 0.8,
#     "analysis_summary": "部分分析认为存在安全隐患，主要是未佩戴安全帽，部分分析认为没有安全隐患...",
#     "validation_comments": "对场景的分析存在问题，这一场景下不需要佩戴安全帽等防护措施，所以不存在安全隐患...", 
#     "improvement_suggestions": "建议在最终报告中强调该场景不需要过多的安全防护..."
# }}
            cnt = 0
            validation_comments, analysis_summary,improvement_suggestions, valid_result = '', '', '', 'N/A'
            while (not (validation_comments and analysis_summary and improvement_suggestions and valid_result != 'N/A')) and cnt < 3:
                cnt += 1
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system", 
                            "content": """
你是一位资深的工业安全审核专家，负责审核其他专家的安全分析结果，其它专家无法投票达成一致，需要你给出最终答案。

请直接返回简单的JSON格式结果，不要使用markdown标记，结果中应该包含如下内容：
{
    "result": 安全等级字母,
    "confidence": 对结果的置信度（0.0-1.0之间的浮点数）,
    "validation_comments": "审核意见和补充建议",
    "analysis_summary": "对所有分析结果的汇总，提取关键信息和共识",
    "improvement_suggestions": "对最终报告的改进建议"
}

请采用积极和建设性的审核态度：
- 综合考虑其它专家的意见，给出你认为的合理答案
- 可以在评论中提出补充建议
- 在analysis_summary中提供对所有分析结果的汇总和改进建议
- 你的结论将用于生成最终报告，可以在improvement_suggestions中提出报告改进建议
"""
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text", 
                                    "text": validation_prompt
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=1000
                )

                # 使用相同的预处理方法处理响应
                try:
                    cleaned_response = self._preprocess_json_response(response.choices[0].message.content)
                    validation_result = json.loads(cleaned_response)
                except:
                    continue

                validation_comments = validation_result.get("validation_comments", "")
                analysis_summary = validation_result.get("analysis_summary", "")
                improvement_suggestions = validation_result.get("improvement_suggestions", "")
                valid_result = validation_result.get('result', "N/A")


            self.history.append("\n多次分析结果不一致，进行自我修正:\n" + cleaned_response)
            
            # 整合验证结果
            validated_result = {
                **result,
                "validation_info": {
                    "validation_comments": validation_comments,
                    "analysis_summary": analysis_summary,
                    "improvement_suggestions": improvement_suggestions
                }
            }

            validated_result.update({'result': valid_result})
            validated_result["confidence"] = validation_result.get("confidence", 0.7)

            validated_result["validation_info"].update({'confidence': validated_result["confidence"], 'result': validated_result['result']})
                
            return validated_result
                        
        except Exception as e:
            #print(response.choices[0].message.content)
            self.logger.error(f"自我修正过程失败: {str(e)}")
            return result
        
    def _self_validate_result(self, result: Dict[str, Any], scene_info_text: str, image_analysis: str, base64_image: str, all_results: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """对分析结果进行自我检验，包含所有推理过程
        [
        {"result": "D", "answer": "分析1：发现工人未佩戴安全帽，存在直接安全风险。"},
        {"result": "D", "answer": "分析2：工人头部裸露，高炉环境要求强制佩戴安全帽。"},
        {"result": "C", "answer": "分析3：虽然工人未戴安全帽，但可能只是短暂停留，风险等级稍低。"} // 假设其中一次分析结果不同
        ]
        """
        try:
            
            # 构建所有推理过程部分
            reasoning_process = ""
            if all_results:
                reasoning_parts = []
                cnt = 0
                for res in all_results:
                    if isinstance(res, dict) and res.get('result', 'N/A') == result['result']:
                        cnt += 1
                        reasoning_parts.append(f"分析 {cnt}: {res.get('answer', 'N/A')}")
                
                if reasoning_parts:
                    reasoning_process = "3. 所有分析过程：\n" + "\n\n".join(reasoning_parts)
#1. 图像描述：{image_analysis}        
            validation_prompt = f"""
作为工业安全专家，请对以下分析结果进行审核。

{self.level}

原始分析信息：

1. 场景信息：
{scene_info_text}

2. 综合分析结果：
安全等级：{result['result']}, {self.level_map.get(result['result'], '')}
置信度：{result.get('confidence', 'N/A')}

{reasoning_process}

"""
            
            
# 请直接返回简单的JSON格式结果，不要使用markdown标记，示例：
# {{
#     "is_valid": true, 
#     "revised_result": "D",
#     "confidence_adjustment": 0.9,
#     "analysis_summary": "多数分析认为不存在安全隐患，因为该场景没有必要佩戴安全帽等防护装备...",
#     "validation_comments": "分析基本准确，建议补充考虑...", 
#     "improvement_suggestions": "建议在最终报告中强调场景无安全防护必要..."
# }}
            cnt = 0
            validation_comments, analysis_summary, improvement_suggestions, revised_result = '', '', '', 'N/A'
            while (not (validation_comments and analysis_summary and improvement_suggestions and revised_result != 'N/A')) and cnt < 3:
                cnt += 1
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system", 
                            "content": f"""
你是一位资深的工业安全审核专家，负责审核其他专家的安全分析结果。

请直接返回简单的JSON格式结果，不要使用markdown标记，结果中应该包含如下内容：
{{
    "is_valid": true/false,  # 只要基本正确就为true
    "revised_result": 安全等级字母,
    "validation_comments": "审核意见和补充建议",
    "confidence_adjustment": 置信度修正系数（{self.confidence_threshold}-1.0之间的浮点数）,
    "analysis_summary": "对所有分析结果的汇总，提取关键信息和共识",
    "improvement_suggestions": "对最终报告的改进建议"
}}

请采用积极和建设性的审核态度：
- 如果整体分析基本正确，安全等级判定合理，即可认为验证通过（is_valid=true）
- 只有在分析存在重大错误或安全等级判定不当时，才判定为未通过（is_valid=false）
- 如果有需要补充或完善的地方，可以在validation_comments中提出建议
- 请考虑所有推理过程，评估最终结果是否合理
- 你的结论将用于生成最终报告，可以在improvement_suggestions中提出报告改进建议
"""
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text", 
                                    "text": validation_prompt
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=1000
                )
                try:
                    # 使用相同的预处理方法处理响应
                    cleaned_response = self._preprocess_json_response(response.choices[0].message.content)
                    validation_result = json.loads(cleaned_response)
                except:
                    continue
            
                revised_result = validation_result.get("revised_result", "N/A")
                validation_comments = validation_result.get("validation_comments", "")
                analysis_summary = validation_result.get("analysis_summary", "")
                improvement_suggestions = validation_result.get("improvement_suggestions", "")


            self.history.append("\n自我检验结果:\n" + response.choices[0].message.content)
            
            # 整合验证结果
            validated_result = {
                **result,
                "validation_info": {
                    "is_valid": validation_result.get("is_valid", False),
                    "validation_comments": validation_comments,
                    "analysis_summary": analysis_summary,
                    "improvement_suggestions": improvement_suggestions,
                }
            }

            # validated_result['result'] = revised_result
            need_human = ''
            
            # 如果验证不通过，调整置信度
            if not validation_result.get("is_valid", False):
                validated_result["confidence"] *= validation_result.get("confidence_adjustment", 0.7)
                need_human = '验证报告未通过'

            validated_result["validation_info"].update({'confidence': validated_result["confidence"], 'result': validated_result['result']})
                
            return validated_result, need_human
                        
        except Exception as e:
            #print(response.choices[0].message.content)
            self.logger.error(f"自我检验过程失败: {str(e)}")
            return result
        
    def _generate_final_report(self, result: Dict[str, Any], scene_info_text: str, 
                              image_analysis: str, base64_image: str, all_results: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """生成最终的完整分析报告"""
        try:
            
            # # 获取验证信息中的汇总和建议
            # reasoning_process = "无"
            # if all_results:
            #     reasoning_process = ""
            #     reasoning_parts = []
            #     for i, res in enumerate(all_results):
            #         if isinstance(res, dict):
            #             reasoning_parts.append(f"分析 {i+1}:\n安全等级: {res.get('result', 'N/A')}\n分析说明: {res.get('answer', 'N/A')}")
            #     if reasoning_parts:
            #         reasoning_process = "\n\n".join(reasoning_parts)

            analysis_summary = result.get("validation_info", {}).get("analysis_summary", "")
            improvement_suggestions = result.get("validation_info", {}).get("improvement_suggestions", "")
            validation_comments = result.get("validation_info", {}).get("validation_comments", "验证通过")

            #1. 场景描述： v{image_analysis}
            report_prompt = f"""
作为工业安全专家，请基于以下信息生成一份完整的安全分析报告：

{self.level}

1. 场景信息：
{scene_info_text}

2. 分析结果：
安全等级：{result['result']}, {self.level_map.get(result['result'], '')}
置信度：{result.get('confidence', 'N/A')}

3. 分析结果汇总：
{analysis_summary}

4. 验证意见：
{validation_comments}

5. 改进建议：
{improvement_suggestions}
"""
            
# ，示例：
# {{"scene_summary": "工人在操作叉车", 
# "hazard_analysis": "未佩戴安全帽",
# "improvement_suggestions": "需要立即整改，应该立即佩戴安全帽",
# "revised_answer": "工人在操作叉车时未佩戴安全帽，违反了基本安全规定，因此结果是C"}}

            messages = [
                    {
                        "role": "system",
                        "content": """
你是一位资深的工业安全专家，请生成专业、完整的安全分析报告。
请直接返回简单的JSON格式结果，不要使用markdown标记，避免使用换行符或特殊字符
分析结果应该简明扼要，避免使用换行符或特殊字符。
请特别注意参考提供的分析结果汇总和改进建议，确保最终报告全面且准确。
包含revised_answer字段，提供根据验证意见和改进建议修正后的完整分析说明。
你的结果一定要与安全等级一致。

返回结果应该包含如下内容：
{"scene_summary": "场景概述",
"hazard_analysis": "安全隐患分析",
"improvement_suggestions": "关于隐患改进建议",
"revised_answer": "根据验证意见和改进建议修正后的完整分析说明"}

                        """
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text", 
                                "text": report_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
            ]

            cnt = 0
            final_report = {}
            while 'scene_summary' not in final_report and 'hazard_analysis' not in final_report and 'improvement_suggestions' not in final_report and 'revised_answer' not in final_report and cnt < 3:
                cnt += 1
                response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                    max_tokens=2000
                )
                response_text = response.choices[0].message.content

            # 使用相同的预处理方法处理响应
                try:
                    cleaned_response = self._preprocess_json_response(response_text)
                    final_report = json.loads(cleaned_response)
                except:
                    continue
                
            try:
                # 整合所有信息
                comprehensive_result = {
                    **result,
                    "comprehensive_analysis": final_report,
                    "analysis_summary": analysis_summary
                }

                # 如果有修正后的answer，更新到结果中
                comprehensive_result["answer"] = final_report["revised_answer"] if "revised_answer" in final_report else analysis_summary
                
                return comprehensive_result
                
            except Exception as e:
                self.logger.error(f"生成最终报告失败: {str(e)}")
                # 返回原始结果，并添加错误信息
                return {
                    **result,
                    "report_generation_error": str(e),
                    "raw_response": response_text
                }
        except Exception as e:
            self.logger.error(f"生成最终报告过程失败: {str(e)}")
            # 返回原始结果，并添加错误信息
            return {
                **result,
                "report_generation_error": str(e),
                "error_stage": "report_generation_preparation"
            }
        

    def _build_scene_info_prompt(self, scene_info: Dict[str, Any]) -> str:
        """根据配置选项构建场景信息提示"""
        scene_info_parts = []
        if self.use_box:
            scene_info_parts.append(f"目标检测：{scene_info['general_boxes']}")
        if self.use_sg:
            scene_info_parts.append(f"场景关系：{scene_info['sg_triples']}")
        if self.use_kg:
            scene_info_parts.append(f"知识图谱规则：{scene_info['kg_triples']}")
            
        scene_info_text = "\n".join(scene_info_parts) if scene_info_parts else "仅基于图像分析"
            
        return scene_info_text

    def _preprocess_json_response(self, response: str) -> str:
        """预处理模型返回的JSON字符串，移除可能存在的markdown代码块标记和处理特殊字符"""
        try:
            # 1. 处理字符串中的换行符,使用空格替换保持可读性
            response = response.replace('\n', ' ').strip()
            
            # 2. 尝试修复常见的JSON格式问题
            try:
                # 如果是裸的JSON对象格式,直接尝试解析
                if response.startswith('{') and response.endswith('}'):
                    json.loads(response)  # 验证JSON是否有效
                    return response
                else:
                    # 尝试提取JSON内容
                    start = response.find('{')
                    end = response.rfind('}')
                    if start != -1 and end != -1:
                        response = response[start:end + 1]
                        json.loads(response)  # 验证提取的内容是否为有效JSON
                        return response
                            
            except json.JSONDecodeError:
                # 如果无法解析,构建新的JSON对象
                try:
                    # 提取可能的answer和result内容
                    answer = ""
                    result = ""
                    
                    # 使用更安全的方式分割和提取内容
                    parts = response.split('",')
                    for part in parts:
                        if 'answer' in part.lower():
                            answer = part.split(':')[-1].strip().strip('"')
                        elif 'result' in part.lower():
                            result = part.split(':')[-1].strip().strip('"')
                    
                    # 使用json.dumps正确处理字符串转义
                    return json.dumps({
                        "answer": answer,
                        "result": result
                    })
                except Exception:
                    # 如果仍然失败,返回一个错误JSON对象
                    return json.dumps({
                        "answer": "解析响应失败",
                        "result": "ERROR"
                    })
                        
        except Exception as e:
            self.logger.error(f"JSON预处理失败: {str(e)}")
            raise

    def _get_result_statistics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """统计多次分析的结果分布"""
        safety_levels = {}
        answers = []
        
        for result in results:
            if isinstance(result, dict):
                level = result.get('result', '')
                safety_levels[level] = safety_levels.get(level, 0) + 1
                answers.append(result.get('answer', ''))
        
        return {
            "safety_level_distribution": safety_levels,
            "total_analyses": len(results),
            "valid_analyses": len([r for r in results if isinstance(r, dict)]),
            "unique_answers": answers
        }

    def _filter_kg_rules(self, base64_image: str, kg_triples: List[Tuple[str, str, str]], image_analysis: str) -> List[Tuple[str, str, str]]:
        """过滤知识图谱规则，只保留与当前场景相关的规则
        
        Args:
            base64_image: base64编码的图像
            kg_triples: 原始知识图谱规则列表
            image_analysis: 图像分析结果
            
        Returns:
            List[Tuple[str, str, str]]: 过滤后的知识图谱规则列表
        """
        try:
            if not kg_triples:
                return []
            
            # 构建规则验证提示
            # rules_text = "\n".join([f"- {s} {p} {o}" for s, p, o in kg_triples])
# 场景描述：{image_analysis}       
            validation_prompt = f"""
作为工业安全专家，请帮助验证以下安全规则是否适用于当前场景。

待验证的安全规则：
{kg_triples}

请仔细分析场景，判断每条规则是否适用。
返回一个简单的JSON格式结果：
{{"filtered_rules": [
    ["主语", "谓语", "宾语"],  // 适用的规则
    ...
]}}

注意：
1. 只返回确实适用于当前场景的规则
2. 如果规则提到的对象或行为在场景中不存在，则不应包含该规则
3. 保持规则的原始格式，不要修改规则内容
"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """
你是一位工业安全专家，负责验证安全规则是否适用于具体场景。
请直接返回JSON格式结果，包含过滤后的规则列表。
只保留确实与当前场景相关的规则。
返回格式：
{{"filtered_rules": [
    ["主语", "谓语", "宾语"],  // 适用的规则
    ...
]}}
                        """
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": validation_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000
            )
            
            # 处理响应
            cleaned_response = self._preprocess_json_response(response.choices[0].message.content)
            result = json.loads(cleaned_response)
            
            # 返回过滤后的规则
            filtered_rules = result.get("filtered_rules", kg_triples)
            self.history.append(f"\n知识图谱规则过滤:\n原始规则数: {len(kg_triples)}\n过滤后规则数: {len(filtered_rules)}")
            return filtered_rules
            
        except Exception as e:
            self.logger.error(f"知识图谱规则过滤失败: {str(e)}")
            # 发生错误时返回原始规则
            return kg_triples

    
    def _filter_kg_texts(self, base64_image: str, kg_triples: List[Tuple[str, str, str]], image_analysis: str) -> str:
        """过滤知识图谱规则，只保留与当前场景相关的规则
        
        Args:
            base64_image: base64编码的图像
            kg_triples: 原始知识图谱规则列表
            image_analysis: 图像分析结果
            
        Returns:
            List[Tuple[str, str, str]]: 过滤后的知识图谱规则列表
        """
        try:
            if not kg_triples:
                return []
            #TODO 文本提取
            if not self.triple_texts:
                self._load_knowledge_texts()
            
            kg_triples = [self.triple_texts[str(tuple(x))] for x in kg_triples]

            # 构建规则验证提示
            # rules_text = "\n".join([f"- {s} {p} {o}" for s, p, o in kg_triples])
# 场景描述：{image_analysis}       
            validation_prompt = f"""
作为工业安全专家，请帮助验证以下安全规则是否适用于当前场景。

待验证的安全规则：
{kg_triples}

请仔细分析场景，判断每条规则是否适用，返回对场景有用的规则。
"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """
你是一位工业安全专家，负责验证安全规则是否适用于具体场景。
请直接返回过滤后的规则列表，只保留确实与当前场景相关的规则。
以列表形式返回内容，不要使用markdown标记，尽量避免多余空格和换行。
返回格式：["规则1", "规则2", "规则3"]

注意：
1. 只返回确实适用于当前场景的规则
2. 如果规则提到的对象或行为在场景中不存在，则不应包含该规则
3. 可以节选规则中的有效内容，但不要修改规则内容
"""
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": validation_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            self.logger.error(f"知识图谱文本过滤失败: {str(e)}")
            # 发生错误时返回原始规则
            return kg_triples

    def analyze(self, image, report_callback=None, scene_info=None) -> Dict[str, Any]:
        """分析车间图像中的安全隐患
        
        Args:
            image: PIL.Image 格式的图像
            report_callback: 回调函数，用于在每次获得分析报告时通知前端
            
        Returns:
            Dict[str, Any]: 分析结果
        """
        # 不再需要保存当前图像路径
        # self.current_image_path = image_path
        all_results = []
        
        try:
            # 初始化
            self.history.append(f"开始分析图片")
            
            # 获取场景图和知识图谱信息
            if not scene_info:
                scene_info = self.scene_graph_provider.get_scene_information(image)
            self.history.append(f"获取场景信息:\n{json.dumps(scene_info, ensure_ascii=False, indent=2)}")
            
            # 图像编码 - 需要修改为接受 PIL.Image
            base64_image = self._encode_image_pil(image)
            
            # # 图像整体分析
            # image_analysis = self._analyze_image(base64_image)
            # self.history.append(f"图像整体分析结果:\n{image_analysis}")
            image_analysis = ''
            t0 = time.time()

            # 过滤知识图谱规则
            if self.use_kg and 'kg_triples' in scene_info and type(scene_info['kg_triples'])==list:
                # scene_info['kg_triples'] = self._filter_kg_rules(
                #     base64_image,
                #     scene_info['kg_triples'],
                #     image_analysis
                # )
                scene_info['kg_triples'] = self._filter_kg_texts(
                    base64_image,
                    scene_info['kg_triples'],
                    image_analysis
                )
            t1 = time.time()
            
            # 构建场景信息
            scene_info_text = self._build_scene_info_prompt(scene_info)
            
            # 多次分析
            for i in range(self.validation_times):
                result_dict = self._analyze_result(
                    base64_image, image_analysis, scene_info_text, i
                )
                
                if result_dict:
                    all_results.append(result_dict)
                    # 每次获得分析结果时，通过回调函数通知前端
                    if report_callback:
                        report_callback({
                            'step': 'analysis',
                            'current_analysis': i + 1,
                            'total_analyses': self.validation_times,
                            'latest_result': result_dict,
                            'all_results': all_results,
                            'partial_result': {
                                'current_step': f'第{i+1}次分析',
                                'analysis_count': len(all_results),
                                'latest_analysis': result_dict
                            },
                            'progress': int((i + 1) / self.validation_times * 80),
                        })
            t2 = time.time()
            
            # 获取多数结果和置信度
            majority_result, confidence = self._get_majority_result(all_results)
            self.history.append(f"\n多数结果分析:\n结果: {json.dumps(majority_result, ensure_ascii=False, indent=2)}\n置信度: {confidence}")
            
            if confidence >= self.confidence_threshold:
                valid_result = {
                    'result':majority_result,
                    "confidence": confidence,
                }
                
                # 进行自我检验，传入所有分析结果
                valid_result, need_human = self._self_validate_result(valid_result, scene_info_text, image_analysis, base64_image, all_results)
                

                if report_callback:
                    report_callback({
                        'step': 'self_valid',
                        'partial_result': {
                            'current_step': '生成自我验证报告',
                            'latest_analysis': valid_result.get('validation_info', {}), 
                        },   
                        'progress': 90,
                    })
                
            
            else:
                # 多次分析结果不一致
                result = {
                    "result": "需要人工复核",
                    "confidence": 1,
                }
                
                # 进行自我检验
                valid_result = self._self_revise_result(result, scene_info_text, image_analysis, base64_image, all_results)
                need_human = '多次分析结果不一致'
                
                # 通知前端验证完成
                if report_callback:
                    report_callback({
                        'step': 'self_revise',
                        'partial_result': {
                            'current_step': '生成自我修正报告',
                            'validation_info': valid_result.get('validation_info', {})
                        },
                        'progress': 90,
                    })
                
                
                
                # return valid_result
            t3 = time.time()
            
            # 生成最终报告
            comprehensive_result = self._generate_final_report(
                valid_result, scene_info_text, image_analysis, base64_image, all_results
            )
            t4 = time.time()
            comprehensive_result['time'] = [t1-t0, t2-t1, t3-t2, t4-t3]
                
            # # # 通知前端最终报告已生成
            # if report_callback:
            #     report_callback({
            #         'step': 'complete',
            #         'final_report': comprehensive_result,
            #         'partial_result': {
            #             'current_step': '分析完成',
            #             'final_result': comprehensive_result
            #         },
            #         'progress': 100,
            #     })
            
            self.history.append(f"\n最终分析报告:\n{json.dumps(comprehensive_result, ensure_ascii=False, indent=2)}")
            return comprehensive_result, need_human
            
        except Exception as e:
            error_msg = f"分析失败: {str(e)}"
            self.history.append(f"\n分析过程发生错误:\n{error_msg}")
            
            # 报告错误
            if report_callback:
                report_callback({
                    'step': 'error',
                    'error': error_msg
                })
            
            raise self.ImageAnalysisError(error_msg)