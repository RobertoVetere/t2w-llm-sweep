import numpy as np, torch, importlib, sys
import iter1; d=np.load('cases.npz');X=torch.tensor(d['X']);y=d['y']
n=iter1.Net(int(d['rpm'][0]))
with torch.no_grad():
    for i in range(6): print(i,y[i],n(X[i:i+1]).numpy().round(2))
