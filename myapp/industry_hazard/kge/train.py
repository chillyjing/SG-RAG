from industry_hazard.kge.model_api import KGEModel
import argparse

parser = argparse.ArgumentParser('Train a KGE model', add_help=False)
parser.add_argument('--dataset', default='our', type=str)
parser.add_argument('--save_path', default='./', type=str)
parser.add_argument('--lr', default=1e-2, type=float)
parser.add_argument('--n_epochs', default=1500, type=int)
parser.add_argument('--gpu', default=-1, type=int)


model_names = ['ica', 'sattle-twomult', 'sattle-tucker']
args = parser.parse_args()
for model_name in model_names:
    dr = 0.01 if model_name == 'ica' else 0.4
    model = KGEModel(gpu=args.gpu, dataset=args.dataset, batch_size=1024,
                    num_heads=8,
                    d_k=8,
                    d_v=16,
                    d_model=20,
                    d_inner=64,
                    dr_enc=dr,
                    dr_pff=dr,
                    dr_sdp=dr,
                    dr_mha=dr,
                    model_name=model_name
                    )

    model.train(n_epochs=args.n_epochs, lr=args.lr, save_path=args.save_path)
