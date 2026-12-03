import numpy as np, torch, importlib, sys
sys.path.insert(0,'.')
m=importlib.import_module(sys.argv[1])
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=m.Net({'P':1,'rated_slip':0.04})
for name,xx in [('3ph',X),('A',X[:,:1]),('A x1000',1000*X[:,:1]),('3ph 2s',X[:,:,:6400]),('A 2s',X[:,:1,6400:]),('A 1s',X[:,:1,:3200])]:
    L=net(xx); print(name, y, L.argmax(1).tolist()); print(np.round(L.numpy(),2))
