from industry_hazard.kge.model_api import KGEModel

model = KGEModel(dataset='id1')
model.train(batch_size=256, n_epochs=2000, lr=0.001)
model = KGEModel(dataset='id',model_config='./pth/id1/ica_params.json', model_params='./pth/id1/ica_model.pth')
model.merge(0.8)

