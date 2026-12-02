import numpy as np, torch
from iter1 import Net
d=np.load('cases.npz')
for i in range(6):
    n=Net(int(d['rpm'][i])); print(i,d['y'][i],n(torch.tensor(d['X'][i])[None,None]).detach().numpy().round(2))
