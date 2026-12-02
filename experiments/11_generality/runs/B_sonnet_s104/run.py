import numpy as np, torch
from iter1 import Net
d=np.load('cases.npz')
for i in range(6):
    n=Net(float(d['rpm'][i])); x=torch.tensor(d['X'][i])[None,None]
    print(i,d['y'][i],n.band_kurtosis(x).detach().numpy().round(1),n(x).detach().numpy().round(2))
