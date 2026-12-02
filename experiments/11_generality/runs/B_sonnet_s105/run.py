import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i])[None,None]; r=float(d['rpm'][i])
    with torch.no_grad(): print(d['y'][i],Net(r)(x).numpy().round(2),HandNet(r)(x).numpy().round(2))
