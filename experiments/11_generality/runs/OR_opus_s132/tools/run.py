import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s132')
import numpy as np, torch
from iter1 import Net, _collides
from t2w_base import HandNet, fault_orders
d=np.load('/tmp/wsp11/OR_opus_s132/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None]); n=Net(float(R[i]))
    with torch.no_grad(): o=n(x); o1=HandNet(float(R[i]))(x)
    print(i,y[i],o.numpy().round(2),int(o.argmax()), 'NIRB same as v1:',torch.allclose(o[:,:3],o1[:,:3]), 'nharm',n.n_or)
for r in (1730,1750,1772,1797): print(r,[h for h in (1,2,3,4) if _collides(h,fault_orders(),r/60)])
