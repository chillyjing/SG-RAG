import torch, logging, os
import numpy as np
from datetime import datetime
from torch.optim.lr_scheduler import StepLR, LinearLR
from .utils import fix_seed, get_mappings, get_main, setup_logger
from .model import ICA, SAttLE
from tqdm import tqdm
import json
import torch.nn.functional as F


class KGEModel(object):
    def __init__(self,
                 n_layers=1,
                 gpu=0,
                 dataset="id",
                 num_heads=32,
                 d_k=32,
                 d_v=50,
                 d_model=100,
                 d_inner=2048,
                 dr_enc=0.4,
                 dr_pff=0.2,
                 dr_sdp=0.1,
                 dr_mha=0.3,
                 model_name='ica',
                 model_config=None,
                 model_params=None,
                 **kargs
                 ):
        if model_config:
            with open(model_config) as f:
                config = json.load(f)
            # for key, value in config.items():
            #     if type(value) == str:
            #         exec(f'{key} = "{value}"')
            #     else:
            #         exec(f'{key} = {value}')
            print("load config from json but not input")
            config['model_params'] = model_params
            self.__init__(**config)
            return


        self.d_embed = d_model
        self.dataset = dataset

        path = os.path.dirname(os.path.abspath(__file__))
        ds_dir_name = f'./data/{dataset}/'
        ds_dir_name = os.path.join(path, ds_dir_name)

        # save params for init
        self.params = {
            'n_layers': n_layers,
            'gpu': gpu,
            'dataset':dataset,
            'num_heads': num_heads,
            'd_k': d_k,
            'd_v': d_v,
            'd_model': d_model,
            'd_inner': d_inner,
            'dr_enc': dr_enc,
            'dr_pff': dr_pff,
            'dr_sdp': dr_sdp,
            'dr_mha': dr_mha,
            'model_name': model_name
        }


        self.entities2ids, self.rels2ids, self.ids2entities, self.ids2rels = get_mappings(
            [ds_dir_name + 'train.txt']
        )  # 这四个可以用来映射id
        self.use_cuda = gpu >= 0 and torch.cuda.is_available()

        self.train_data = get_main(
            ds_dir_name,
            'train.txt',
            self.entities2ids,
            self.rels2ids,
            add_inverse=True
        )['triples']

        

        num_nodes = len(self.entities2ids.keys())
        num_rels = len(self.rels2ids.keys())

        self.model_name = model_name
        if self.use_cuda:
            torch.cuda.set_device(gpu)
        if model_name == 'sattle-twomult':
            seed_value = 11  # 2411
            fix_seed(seed_value, random_lib=True, numpy_lib=True, torch_lib=True)
            self.model = SAttLE(num_nodes,
                                num_rels,
                                n_layers,
                                self.d_embed,
                                d_k,
                                d_v,
                                d_model,
                                d_inner,
                                num_heads,
                                **{'dr_enc': dr_enc,
                                   'dr_pff': dr_pff,
                                   'dr_sdp': dr_sdp,
                                   'dr_mha': dr_mha,
                                   'decoder': 'twomult'})
        elif model_name == 'sattle-tucker':
            seed_value = 12  # 2411
            fix_seed(seed_value, random_lib=True, numpy_lib=True, torch_lib=True)
            self.model = SAttLE(num_nodes,
                                num_rels,
                                n_layers,
                                self.d_embed,
                                d_k,
                                d_v,
                                d_model,
                                d_inner,
                                num_heads,
                                **{'dr_enc': dr_enc,
                                   'dr_pff': dr_pff,
                                   'dr_sdp': dr_sdp,
                                   'dr_mha': dr_mha,
                                   'decoder': 'sattle'})
        else:
            seed_value = 2411
            fix_seed(seed_value, random_lib=True, numpy_lib=True, torch_lib=True)
            self.model = ICA(num_nodes,
                             num_rels,
                             n_layers,
                             self.d_embed,
                             d_k,
                             d_v,
                             d_model,
                             d_inner,
                             num_heads,
                             **{'dr_enc': dr_enc,
                                'dr_pff': dr_pff,
                                'dr_sdp': dr_sdp,
                                'dr_mha': dr_mha})
        if self.use_cuda:
            self.model.cuda()

        if model_params:
            self.load_params(model_params)

    def train(self, batch_size = 256, start=10, n_epochs=1000, lr=0.001, lr_decay=0.995, lr_step_decay=3, decay_until=1050, save_epochs=50, save_path='./pth'):

        n_samples = self.train_data.shape[0] // 2
        batch_size = batch_size // 2
        packed_train_data = [
            np.vstack(
                (self.train_data[i * batch_size:min((i + 1) * batch_size, n_samples)],
                 self.train_data[i * batch_size + n_samples:min((i + 1) * batch_size, n_samples) + n_samples])
            )
            for i in range(int(np.ceil(n_samples / batch_size)))
        ]

        exec_name = datetime.today().strftime('%Y-%m-%d-%H-%M') + '-' + self.dataset
        os.makedirs('./log', exist_ok=True)
        log_file_path = './log/' + exec_name + '.log'
        logger = setup_logger(name=exec_name, level=logging.INFO, log_file=log_file_path)
        logger.info('start training...')

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler1 = LinearLR(optimizer, start_factor=0.1, total_iters=start)
        scheduler = StepLR(optimizer, step_size=lr_step_decay, gamma=lr_decay)

        os.makedirs(os.path.join(save_path, self.dataset), exist_ok=True)

        # training loop

        with tqdm(total=n_epochs, ncols=50) as _tqdm:
            for epoch in range(1, n_epochs + 1):
                _tqdm.set_description('epoch: {}/{}'.format(epoch, n_epochs))

                for edges in packed_train_data:
                    self.model.train()

                    edges = torch.as_tensor(edges)

                    if self.use_cuda:
                        edges = edges.cuda()

                    scores = self.model(edges)
                    loss = self.model.cal_loss(scores, edges, use_cuda=self.use_cuda)
                    loss.backward()
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)  # clip gradients

                    optimizer.step()
                    optimizer.zero_grad()

                if start < epoch <= decay_until:
                    scheduler.step()
                if epoch <= start:
                    scheduler1.step()
                _tqdm.set_postfix({'loss': '{:.7f}'.format(loss.item())})

                # validation
                if epoch >= save_epochs and epoch % 100 == 0:

                    torch.save({'state_dict': self.model.state_dict(), 'epoch': epoch},
                                            os.path.join(save_path, self.dataset, f'{self.model_name}_model.pth'))
                    with open(os.path.join(save_path, self.dataset, f'{self.model_name}_params.json'), 'w') as f:
                        json.dump(self.params, f)
                _tqdm.update(1)

        logger.info('training done!')
        return

    def load_params(self, model_file):
        # self.model = torch.load(model_file)
        self.model.load_state_dict(torch.load(model_file, map_location=torch.device('cpu'))["state_dict"])
        return

    def get_embedding(self, entity):
        return self.model.tr_ent_embedding[self.entities2ids[entity]].clone().detach()

    def align(self, entity_list, threshold=0.9):  # 必须先load_params
        self.use_cuda = False
        self.model.cpu()
        self.model.eval()
        vectors = np.zeros((len(entity_list), self.d_embed))

        entity_list = [x for x in entity_list if x in self.entities2ids.keys()]
        removed = [x for x in entity_list if x not in self.entities2ids.keys()]
        if removed: print(f'Entities {removed} in entity_list not in database during align!')

        for i, entity in enumerate(entity_list):
            vectors[i, :] = self.get_embedding(entity) / np.linalg.norm(self.get_embedding(entity), 2)
        vectors_for_out = vectors.reshape((len(entity_list) * 10, -1))
        vectors_for_out = vectors_for_out.mean(axis=-1)
        vectors_for_out = vectors_for_out.reshape((len(entity_list), -1))

        vectors_for_out -= np.min(vectors_for_out)
        vectors_for_out /= np.max(vectors_for_out)

        score = np.tril(vectors @ vectors.T, -1)
        score_list = np.unravel_index(np.argsort(score, axis=None), score.shape)
        el = set()

        pairs = []
        max_score = score[score_list[0][-1], score_list[1][-1]]
        for k in range(1, 10):
            i = score_list[0][-k]
            j = score_list[1][-k]
            entity1 = entity_list[i]
            entity2 = entity_list[j]
            if score[i, j] / max_score > threshold and max_score > 0 :#and entity1 not in el and entity2 not in el:
                pairs.append([entity_list[i], entity_list[j]])
                el.add(entity1)
                el.add(entity2)
                # print(score[i, j] / max_score)
        return self.turn_to_out(vectors_for_out, pairs, entity_list), pairs, vectors_for_out


    def turn_to_out(self, vectors_for_out, pairs, entity_list):
        heatmap = [[[j, i, round(vectors_for_out[i][j], 5)] for j in range(len(vectors_for_out[0]))] for i in
                   range(len(vectors_for_out))]
        res1 = [{'id': i, 'entity1': pairs[i][0],
                'entity2': pairs[i][1]} for i in range(len(pairs))]
        res2 = [{'id': i, 'input': entity, 'heatmap': heatmap[i]} for i, entity in enumerate(entity_list)]

        return res1, res2
    

    def merge(self, threshold=0.9):
        entity_vectors = self.model.tr_ent_embedding.clone().detach()
        similarity_matrix = F.cosine_similarity(entity_vectors.unsqueeze(0), entity_vectors.unsqueeze(1), dim=2)
        # torch.diagonal(similarity_matrix).fill_(-1)
        mask = torch.triu(torch.ones_like(similarity_matrix), diagonal=1)
        similarity_matrix = similarity_matrix * mask

        above_threshold_indices = torch.where(similarity_matrix > threshold)
        similar_pairs = list(zip(above_threshold_indices[0], above_threshold_indices[1]))
        for i, j in similar_pairs:
            i, j = int(i), int(j)
            # vector_a = entity_vectors[i]
            # vector_b = entity_vectors[j]
            similarity = similarity_matrix[i, j]
            similarity = float(similarity)
            print(f"实体 {self.ids2entities[i]} 和实体 {self.ids2entities[j]} 的相似度为 {similarity:.2f}")

    def query(self, entity, entity_list=None, threshold=0.5, topk=5):
        if entity in self.entities2ids:
            vector = self.get_embedding(entity)

            if entity_list is None:
                entity_list = list(self.entities2ids.keys())
                entity_vectors = self.model.tr_ent_embedding.clone().detach()
            else:
                _entity_list = []
                for x in entity_list: 
                    if x in self.entities2ids:
                        _entity_list.append(self.entities2ids[x])
                    else:
                        print(f'entity {x} in entity_list not in database')
                entity_vectors = self.model.tr_ent_embedding.clone().detach()[_entity_list, :]

            similarity_matrix = F.cosine_similarity(vector.unsqueeze(0), entity_vectors, dim=1)
            # indices = torch.where(similarity_matrix > threshold)
            # indices = indices[0][:topk]
            # entities = [entity_list[x] for x in indices]
            sorted_indices = torch.argsort(similarity_matrix, descending=True)[:topk]
            filtered_indices = sorted_indices[similarity_matrix[sorted_indices] > threshold]
            entities = [entity_list[x] for x in filtered_indices]

            return entities

        else:
            print(f'entity {entity} not in database')
            return []


    def query_triples(self, entities, file, mode='any', rels=None):

        res = []
        with open(file, 'r') as f:
            triples = [line.strip().split('\t') for line in f.readlines()]
        
        for triple in triples:
            if rels is not None:
                if triple[1] not in rels:
                    continue
                
            if mode == 'any':
                if triple[0] in entities or triple[2] in entities:
                    res.append(triple)
            if mode == 'all':
                if triple[0] in entities and triple[2] in entities:
                    res.append(triple)
            if mode == 'head':
                if triple[0] in entities:
                    res.append(triple)
            if mode == 'tail':
                if triple[2] in entities:
                    res.append(triple)
        return res
        




