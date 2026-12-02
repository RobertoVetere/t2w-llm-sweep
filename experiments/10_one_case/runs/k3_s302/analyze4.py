# Narrow-band kurtosis (kurtogram-like) per case, and envelope spectrum at ball orders, for diagnosing #2
import numpy as np, t2w_base as tb
from scipy.stats import kurtosis
from scipy.signal import firwin, lfilter
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
edges=np.arange(500,24000,1000)
print("cols: band centers kHz", [e/1000+0.5 for e in edges[:-1]])
for i in range(8):
    x=X[i].astype(float); row=[]
    for lo in edges[:-1]:
        h=tb.bandpass(lo,lo+1000,511); b=np.convolve(x,h,'valid'); row.append(kurtosis(b))
    print(i,y[i]," ".join(f"{v:5.1f}" for v in row))
