import numpy as np, torch, sys, importlib
mod=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('cases.npz')
net=mod.Net({'P':1,'rated_slip':0.042})
out=net(torch.tensor(d['X']))
for i,o in enumerate(out): print(i,d['y'][i],d['load'][i],np.round(o.numpy(),2),int(o.argmax()))
print('gate T=1:',net.pair_gate_db(0.05/(3*(7.56-2.5))))
