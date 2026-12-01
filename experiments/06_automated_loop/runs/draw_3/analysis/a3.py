import sys; sys.path.insert(0,'.')
import numpy as np, torch, torch.nn as nn
from iter1 import Net
from t2w_base import fault_orders, FGRID
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
def zspec(i):
    n=Net(float(R[i])); b=n.base; x=torch.tensor(X[i]).view(1,1,-1)
    e=b.pool(b.absum(torch.relu(b.fb(x))))
    z=torch.relu(b.fourier(e)); m=nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,-1)
    med=m.median(1,keepdim=True).values; mad=(m-med).abs().median(1,keepdim=True).values
    return ((m-med)/(1.4826*mad)).numpy()
for i in range(20):
    zs=zspec(i); fr=R[i]/60
    zb=zs[:2].max(0)
    top=np.argsort(zb)[::-1][:8]
    print(i,y[i],' '.join('%.2fx:%.1f'%(FGRID[t]/fr,zb[t]) for t in top))
