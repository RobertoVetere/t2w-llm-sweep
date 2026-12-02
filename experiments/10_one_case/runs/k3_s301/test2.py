import numpy as np, torch
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for r in (1730,1797):
    n=Net(float(r)); g=torch.Generator().manual_seed(99)
    x=torch.randn(100,1,24000,generator=g)
    with torch.no_grad(): o,sc,s=n(x,True)
    print(r,'gauss s mean %.3f std %.3f max %.3f'%(s.mean(),s.std(),s.max()), 'pred counts',np.bincount(o.argmax(1).numpy(),minlength=4))
n=Net(1730.)
with torch.no_grad():
    for i in range(8):
        mi,me=n._mod_index(torch.tensor(X[i:i+1,None])); print(i,y[i],(mi/n.ref).numpy().round(2), (me/me.max()).numpy().round(3))
