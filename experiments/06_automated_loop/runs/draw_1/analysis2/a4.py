import sys; sys.path.insert(0,'.')
import numpy as np, torch, torch.nn as nn
from iter1 import Net
from t2w_base import FGRID
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
i=int(sys.argv[1]); net=Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
with torch.no_grad():
    x=x-x.mean(); e=net.pool(net.absum(torch.relu(net.fb(x)))); K=net.K
    for sub in [False,True]:
        ee=e[:, :K]-(e[:, :K].mean(-1,keepdim=True) if sub else 0)
        z=torch.relu(net.fourier(ee)); m=nn.functional.max_pool1d(z.reshape(K,1,-1),8,8).view(K,net.F)
        for k in range(K):
            s=m[k].numpy(); top=np.argsort(-s)[:5]
            print(sub,k,'mean %.2e sd %.2e'%(s.mean(),s.std()),' '.join(f'{FGRID[j]:.0f}Hz:{(s[j]-s.mean())/s.std():.1f}' for j in top))
