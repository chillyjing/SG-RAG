import json
from PIL import Image
import werkzeug.datastructures
from flask import Flask, send_from_directory, url_for, Response, stream_with_context
from flask_restful import reqparse, Api, Resource

from industry_hazard.infer_class import SGGInfer
from flask_cors import CORS
from dataset import IndustrySGGDataset
from industry_hazard.utils import IndustryHazardAgent, LocalSceneGraphProvider



app = Flask(__name__)
CORS(app)
api = Api(app)

sgginfer = SGGInfer()

parsers = reqparse.RequestParser()
parsers.add_argument('task')


class IndustryAPI(Resource):
    def post(self):
        parser = reqparse.RequestParser()
        parser.add_argument('file', type=werkzeug.datastructures.FileStorage, location='files')
        parser.add_argument('use_kg', type=str, location='form', default='true')
        parser.add_argument('use_sg', type=str, location='form', default='true')
        parser.add_argument('kg_topk', type=int, location='form', default=5)
        parser.add_argument('kg_threshold', type=float, location='form', default=0.8)
        parser.add_argument('sg_topk', type=int, location='form', default=10)
        parser.add_argument('sg_threshold', type=float, location='form', default=0.3)
        parser.add_argument('stream', type=str, location='form', default='false')
        parser.add_argument('validation_times', type=int, location='form')
        

        args = parser.parse_args()
        upload_file = args['file']
        
        im = Image.open(upload_file).convert('RGB')
        ans = sgginfer.infer(im, kg_topk=args.kg_topk, kg_threshold=args.kg_threshold, sg_topk=args.sg_topk, sg_threshold=args.sg_threshold)
        
        if args.stream.lower() == 'true':
            return self.stream_safety_report(ans, args, upload_file)
        else:
            scene_graph_provider = LocalSceneGraphProvider(sgg_model=sgginfer)
            
            safety_agent = IndustryHazardAgent(
                scene_graph_provider=scene_graph_provider,
                use_box=(args.use_sg.lower() == 'true'),
                use_sg=(args.use_sg.lower() == 'true'),
                use_kg=(args.use_kg.lower() == 'true'),
                validation_times=args.validation_times
            )
            
            # 直接传递PIL.Image对象而不是文件路径
            safety_report = safety_agent.analyze(im)
            
            return {
                'img': url_for('show_image', filename=ans[0], _external=True),
                'text': ans[1],
                'entities': ans[2],
                'general_boxes': ans[3],
                'sg_triples': ans[4],
                'kg_triples': ans[5],
                'safety_report': safety_report
            }
    
    def stream_safety_report(self, ans, args, upload_file):
        """流式生成和传输安全报告"""
        # 创建一个生成器函数来流式传输数据
        @stream_with_context
        def generate():
            from queue import Queue
            import threading
            
            # 创建一个队列来存储更新
            update_queue = Queue()
            
            # 首先发送基本信息
            base_info = {
                'img': url_for('show_image', filename=ans[0], _external=True),
                'text': ans[1],
                'entities': ans[2],
                'general_boxes': ans[3],
                'sg_triples': ans[4],
                'kg_triples': ans[5],
                'safety_report': {
                    'status': 'generating',
                    'progress': 0
                }
            }
            yield json.dumps(base_info) + '\n'
            
            # 创建场景图提供者和安全分析代理
            scene_graph_provider = LocalSceneGraphProvider(sgg_model=sgginfer)
            
            safety_agent = IndustryHazardAgent(
                scene_graph_provider=scene_graph_provider,
                use_box=(args.use_sg.lower() == 'true'),
                use_sg=(args.use_sg.lower() == 'true'),
                use_kg=(args.use_kg.lower() == 'true'),
                validation_times=args.validation_times
            )
            
            # 定义回调函数
            def progress_callback(data, status='generating'):
                update_info = {
                    'safety_report': {
                        'status': status,
                        'progress': data.get('progress', 0),
                        'current_step': data.get('current_step', ''),
                        'partial_result': data.get('partial_result', {})
                    }
                }
                update_queue.put(update_info)
            
            # 定义分析线程
            def run_analysis():
                try:
                    # 直接传递PIL.Image对象而不是文件路径
                    result, need_human = safety_agent.analyze(Image.open(upload_file).convert('RGB'), report_callback=progress_callback)
                    # 发送最终结果
                    update_queue.put({
                        'safety_report': {
                            'status': 'completed',
                            'progress': 100,
                            'result': result,
                            'history': safety_agent.history,
                            'need_human': need_human
                        }
                    })
                except Exception as e:
                    # 发送错误信息
                    update_queue.put({
                        'safety_report': {
                            'status': 'error',
                            'error': str(e)
                        }
                    })
                finally:
                    # 添加结束标记
                    update_queue.put(None)
            
            # 启动分析线程
            analysis_thread = threading.Thread(target=run_analysis)
            analysis_thread.start()
            
            # 从队列中获取并发送更新
            while True:
                update = update_queue.get()
                if update is None:  # 结束标记
                    break
                yield json.dumps(update) + '\n'
                update_queue.task_done()
            
            # 等待分析线程结束
            analysis_thread.join()
        
        # 返回流式响应
        return Response(generate(), mimetype='application/x-ndjson')

app.config['IMAGE_FOLDER'] = 'uploads'
api.add_resource(IndustryAPI, '/sgg')


# for dataset
IMG_PATH = "/home/wjw/industry_datasets/all_imgs" 
OUTPUT_LABEL_PATH = '/home/wjw/industry_datasets/captions_remix'

CLASSES = ['N/A', 'glove', 'goggles', 'helmet', 'mask', 'shoe', 'suit', 'vest', 'forklift', 'person', 'chair', 'truck', 'package', 'crane','shovel', 'container', 'tool', 'bin', 'elevator', 'barefoot', 'barehands'] # 'stool', 'scaffold'
REL_CLASSES = ['__background__', 'wears', 'holds', 'drives', 'using', 'looking at', 'near', 'on', 'above', 'under', 'behind', 'part of'] 

industry_sgg_dataset = IndustrySGGDataset(IMG_PATH, OUTPUT_LABEL_PATH, CLASSES, REL_CLASSES)



class DatasetAPI(Resource):
    def post(self):
        parser = reqparse.RequestParser()
        parser.add_argument('id', type=int, location='form')
        args = parser.parse_args()


        saved_img, _, _, _, box_info, rels_info = industry_sgg_dataset.show_one_image_with_name(args.id)

        # TODO anno -> box kg sg
        return {
                'img': url_for('show_image', filename=saved_img, _external=True),
                'box': box_info,
                'sg': rels_info
            }
    
    def get(self):
        return industry_sgg_dataset.count_objects_and_relations()


api.add_resource(DatasetAPI, '/showdataset')

@app.route('/uploads/<filename>')
def show_image(filename):
    return send_from_directory(app.config['IMAGE_FOLDER'], filename)



if __name__ == '__main__':

    app.run(host="0.0.0.0", port=11012, debug=True)