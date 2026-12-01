# z of the envelope spectrum (v1 front end) at k*FTF, best of bands 0,1
import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders(); print('BPFO/FTF',o['bpfo']/o['ftf'])
ks=range(1,21)
print('      '+' '.join(f'{k:5d}' for k in ks))
for i in range(20):
  net=HandNet(int(r[i])); x=torch.tensor(X[i:i+1,None])
  with torch.no_grad():
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
    zs=net.norm(m)[0].numpy()
  fr=r[i]/60; row=[]
  for k in ks:
    f0=k*o['ftf']*fr; idx=np.where(np.abs(FGRID-f0)<=0.01*f0+1)[0]
    row.append(zs[:2][:,idx].max())
  print(f'{i:2d} {y[i]} '+' '.join(f'{v:5.1f}' for v in row))
