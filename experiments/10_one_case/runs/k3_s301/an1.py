import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
from scipy.stats import kurtosis
for i in range(8):
    x=X[i]; 
    s=[]
    for lo,hi in BANDS:
        h=bandpass(lo,hi); yb=np.convolve(x,h,'valid')
        s.append((yb.std(), kurtosis(yb)))
    print(i,y[i],'rms %.3f kurt %.2f'%(x.std(),kurtosis(x)),' '.join('%.3f/%.1f'%a for a in s))
for i in range(8):
    net=HandNet(float(rpm[i])); o,sc=net(torch.tensor(X[i:i+1,None]),True); print(i,sc.numpy().round(2))
