import numpy as np, torch
from iter1 import Net
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(6):
    with torch.no_grad(): o=Net(float(R[i]))(torch.tensor(X[i:i+1,None]))[0]
    print(i,y[i],R[i],o.argmax().item(),[round(v,2) for v in o.tolist()])
