import numpy as np, torch, math, sys, importlib
sys.path.insert(0,'.')
mod=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 't2w_base')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=mod.Net({'P':1,'rated_slip':0.042})
print(net(X))
f=net.features(X)
for i in range(6):
    print(i, 'f0 %.3f floor %.1f'%(float(f['f0'][i]), float(net.floor_db(f,i))))
