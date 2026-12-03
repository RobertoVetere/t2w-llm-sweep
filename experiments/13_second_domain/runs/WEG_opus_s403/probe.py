import numpy as np, torch, math, sys, importlib
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 't2w_base')
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=mod.Net({'P':1,'rated_slip':0.042})
out=net(X)
for i in range(6): print(i,y[i],d['load'][i],[round(v,2) for v in out[i].tolist()], 'pred',int(out[i].argmax()))
f=net.features(X)
for i in range(6): print('floor',i,float(net.floor_db(f,i)), 'f0',float(f['f0'][i]))
