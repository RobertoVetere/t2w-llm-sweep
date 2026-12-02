import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(8):
    n=Net(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad(): o,sc,s=n(x,True)
    print(i,y[i],'pred',int(o.argmax()),o.numpy().round(2),'s=%.2f'%s, 'resid bins',n.n_resid)
