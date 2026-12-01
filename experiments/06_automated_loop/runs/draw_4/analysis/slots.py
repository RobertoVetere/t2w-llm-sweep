import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders()
# extended set of probe orders
probes={'BPFI':o['bpfi'],'2BPFI':2*o['bpfi'],'3BPFI':3*o['bpfi'],'BPFI-1':o['bpfi']-1,'BPFI+1':o['bpfi']+1,
 'BPFO':o['bpfo'],'2BPFO':2*o['bpfo'],'3BPFO':3*o['bpfo'],
 'BSF':o['bsf'],'2BSF':2*o['bsf'],'4BSF':4*o['bsf'],'FTF':o['ftf'],'2FTF':2*o['ftf'],'3FTF':3*o['ftf'],
 'BSF+FTF':o['bsf']+o['ftf'],'2BSF-FTF':2*o['bsf']-o['ftf'],'2BSF+FTF':2*o['bsf']+o['ftf'],'1x':1,'2x':2,'4x':4}
print('     '+' '.join(f'{k:>8s}' for k in probes))
for i in range(20):
  net=HandNet(int(r[i]))
  x=torch.tensor(X[i:i+1,None])
  with torch.no_grad():
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
    zs=net.norm(m)[0].numpy()  # K,F
  fr=r[i]/60
  row=[]
  for k,mult in probes.items():
    f0=mult*fr; tol=0.01*f0+1
    idx=np.where(np.abs(FGRID-f0)<=tol)[0]
    row.append(zs[:2][:,idx].max())   # bands 0,1 only, max
  print(f'{i:2d} {y[i]} '+' '.join(f'{v:8.1f}' for v in row))
