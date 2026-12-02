import numpy as np
from scipy.stats import kurtosis
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
rng=np.random.default_rng(0)
edges=list(range(1000,6001,500))
def kg(x):
    r=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        yb=np.convolve(x,bandpass(lo,hi,511),'valid'); r.append(kurtosis(yb))
    return np.array(r)
print('bands',edges)
for i in range(8): print(i,y[i],kg(X[i]).round(2))
G=np.array([kg(rng.standard_normal(WIN)) for _ in range(30)])
print('gauss mean',G.mean(0).round(2),'std',G.std(0).round(2),'max',G.max(0).round(2))
