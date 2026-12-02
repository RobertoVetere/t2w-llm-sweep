import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
net=HandNet(1750.)
with torch.no_grad():
    yb=net.fb(torch.tensor(X[:,None,:]))[:,0::2].numpy()  # band signals (8,5,T)
    env=net.pool(net.absum(torch.relu(net.fb(torch.tensor(X[:,None,:]))))).numpy()
for i in range(8):
    s='%d y=%d '%(i,y[i])
    for k in range(5):
        b=yb[i,k]; ku=(b**4).mean()/(b**2).mean()**2
        e=env[i,k]; cv=e.std()/e.mean()
        s+='| k%d kurt=%.2f envCV=%.2f rms=%.3f '%(k,ku,cv,np.sqrt((b**2).mean()))
    print(s)
