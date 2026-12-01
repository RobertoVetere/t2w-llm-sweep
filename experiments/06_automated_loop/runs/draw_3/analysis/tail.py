import sys; sys.path.insert(0,'.')
import numpy as np, torch, torch.nn as nn, math
from iter2 import Net, rayleigh_robust_z
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
zs_all=[]
for i in range(5):
    n=Net(float(R[i])); b=n.base; x=torch.tensor(X[i]).view(1,1,-1)
    e=b.pool(b.absum(torch.relu(b.fb(x))))
    m=nn.functional.max_pool1d(torch.relu(b.fourier(e)).view(5,1,-1),8,8).view(5,-1)
    med=m.median(1,keepdim=True).values; mad=(m-med).abs().median(1,keepdim=True).values
    zs_all.append(((m-med)/(1.4826*mad)).numpy().ravel())
z=np.concatenate(zs_all)
for t in [2,3,4,5]:
    # predicted P(z>t) for Rayleigh
    lo,hi=1e-12,0.5
    for _ in range(200):
        p=math.sqrt(lo*hi); 
        if rayleigh_robust_z(p)>t: lo=p
        else: hi=p
    print(t,'empirical %.4f rayleigh %.4f'%((z>t).mean(),p))
print('--- bins inside fault slots only, healthy windows')
zz=[]
for i in range(5):
    n=Net(float(R[i])); b=n.base
    G=b.gather.weight.numpy(); idx=np.where(G.sum(0)>0)[0]
    zz.append(zs_all[i].reshape(5,-1)[:,idx].ravel())
zz=np.concatenate(zz); print('n',zz.size,'max %.2f'%zz.max(),'>2 %.4f >3 %.4f'%((zz>2).mean(),(zz>3).mean()))
