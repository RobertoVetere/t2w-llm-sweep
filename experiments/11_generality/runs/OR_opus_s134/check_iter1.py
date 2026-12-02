import numpy as np, torch, t2w_base as b
from iter1 import Net
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None]); o=Net(float(r[i]))(x)[0]; o0=b.HandNet(float(r[i]))(x)[0]
    print(i,y[i],int(o.argmax()),o.numpy().round(2), 'v1',o0.numpy().round(2))
# slots per rpm
for rp in (1730,1750,1772,1797):
    n=Net(rp); G=n.gather.weight.numpy().reshape(n.nh,n.S,-1)
    print(rp,[sorted(set(b.FGRID[G[s].argmax(1)])) for s in range(n.nh)][-2:])
