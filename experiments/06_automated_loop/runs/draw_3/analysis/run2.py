import sys; sys.path.insert(0,'.')
import numpy as np, torch
from iter2 import Net
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for r in [1730,1750,1772,1797]:
    n=Net(r); print(r,'n_looks %.0f z_det %.2f'%(n.n_looks,n.z_det))
ok=0
for i in range(20):
    out=Net(float(R[i]))(torch.tensor(X[i]).view(1,1,-1))[0].numpy()
    p=out.argmax(); ok+=p==y[i]; print(i,y[i],p,np.round(out,2))
print('acc',ok/20)
