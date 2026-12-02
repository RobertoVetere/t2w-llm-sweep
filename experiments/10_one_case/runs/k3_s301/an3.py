import numpy as np
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
rng=np.random.default_rng(0)
Xs=list(X)+[rng.standard_normal(WIN) for _ in range(3)]
for i,x in enumerate(Xs):
    row=[]
    for lo,hi in BANDS:
        yb=np.convolve(x,bandpass(lo,hi),'valid')
        r=np.abs(yb); L=len(r)//POOL; e=r[:L*POOL].reshape(L,POOL).mean(1)
        row.append('%.3f'%(e.std()/e.mean()))
    print(i, y[i] if i<8 else 'gauss', ' '.join(row))
