import numpy as np, sys, torch
sys.path.insert(0,'.')
from iter1 import Net
from t2w_base import HandNet
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(8):
    x=torch.tensor(X[i:i+1,None,:])
    o,sc,r=Net(float(rpm[i]))(x,return_scores=True)
    o1=HandNet(float(rpm[i]))(x)
    print(i,y[i],int(o.argmax()),f"R={r.item():.1f}dB",np.round(o.numpy()[0],2),"v1",np.round(o1.numpy()[0],2))
