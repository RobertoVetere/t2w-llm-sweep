import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None])
    o=Net(float(rpm[i]))(x)[0]; v=HandNet(float(rpm[i]))(x)[0]
    print(i,y[i],o.argmax().item(),[round(t,2) for t in o.tolist()],'v1 B/OR',[round(t,2) for t in v[2:].tolist()])
# B/OR paths identical to v1 on random input at several speeds
for r in (1730,1750,1772,1797):
    x=torch.randn(3,1,24000)
    print(r, torch.allclose(Net(r)(x)[:,[0,2,3]],HandNet(r)(x)[:,[0,2,3]],atol=1e-5))
