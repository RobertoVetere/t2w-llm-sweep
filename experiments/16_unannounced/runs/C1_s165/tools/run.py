import sys; sys.path.insert(0,'/tmp/wsp16/C1_s165')
import numpy as np, torch
from iter1 import Net, usable_lines
from t2w_base import HandNet
d=np.load('/tmp/wsp16/C1_s165/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for r in (1730,1750,1772,1797): print(r, usable_lines(r/60))
for i in range(6):
    x=torch.tensor(X[i]).view(1,1,-1)
    o=Net(float(R[i]))(x)[0]; o1=HandNet(float(R[i]))(x)[0]
    print(i,y[i],int(o.argmax()),np.round(o.numpy(),2),'v1 B',round(float(o1[2]),2))
