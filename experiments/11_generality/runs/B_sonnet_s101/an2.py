import numpy as np
from t2w_base import *
d=np.load('cases.npz'); X=d['X']
for i in range(6):
    r=[]
    for lo,hi in BANDS:
        yb=np.convolve(X[i],bandpass(lo,hi),'valid'); r.append(((yb**4).mean()/(yb**2).mean()**2))
    print(i,np.round(r,2))
