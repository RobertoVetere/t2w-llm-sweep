import numpy as np, sys, torch
sys.path.insert(0,'.')
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    n=HandNet(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    a=n.absum(torch.relu(n.fb(x)))[0]
    K=(a**4).mean(1)/((a**2).mean(1))**2
    print(i,y[i],K.numpy().round(2))
