import numpy as np, torch, iter1
d=np.load('cases.npz');X=torch.tensor(d['X']);
n=iter1.Net(500.0)
with torch.no_grad():
    print(n.cage(X)); print(n(X))
