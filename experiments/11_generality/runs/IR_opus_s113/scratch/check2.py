import numpy as np, torch
from iter2 import Net
from t2w_base import HandNet
d=np.load('cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i:i+1,None]); r=d['rpm'][i]
    with torch.no_grad():
        o=Net(r)(x)[0]; v=HandNet(r)(x)[0]
    print(i,d['y'][i],o.argmax().item(),np.round(o.numpy(),2),'v1',np.round(v.numpy(),2))
