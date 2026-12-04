import numpy as np, torch, sys, importlib
m=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for f in [0.95,0.97,0.98,0.99,0.995,1.0,1.005,1.01,1.02,1.03,1.05]:
    net=m.Net(500*f); o=net(X)
    print(f, o.argmax(1).tolist(), np.round(o[:,1:].numpy().max(0),2), np.round(o[0].numpy(),2))
