import numpy as np, torch, t2w_base as tb
from scipy.stats import kurtosis
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y, rpm)
o=tb.fault_orders(); print(o)
for i in range(8):
    x=X[i].astype(float)
    print(f"#{i} y={y[i]} rms={x.std():.3f} kurt={kurtosis(x):.2f} crest={np.abs(x).max()/x.std():.1f}")
    for lo,hi in tb.BANDS:
        h=tb.bandpass(lo,hi); b=np.convolve(x,h,'valid')
        print(f"   band {lo}-{hi}: rms={b.std():.4f} kurt={kurtosis(b):.2f}")
