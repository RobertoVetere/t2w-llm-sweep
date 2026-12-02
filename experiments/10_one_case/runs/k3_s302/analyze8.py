# Kurtosis per cage revolution (sub-window = 1/FTF): median and min over revolutions, per v1 band
import numpy as np, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(8):
    x=X[i].astype(float); fr=rpm[i]/60; n=int(round(48000/(o['ftf']*fr)))
    r=[]
    for lo,hi in tb.BANDS:
        b=np.convolve(x,tb.bandpass(lo,hi),'valid'); m=len(b)//n; s=b[:m*n].reshape(m,n); s=s-s.mean(1,keepdims=True)
        k=(s**4).mean(1)/(s**2).mean(1)**2-3; r.append(k)
    print(i,y[i],n,m," | ".join(f"med {np.median(k):5.2f} min {k.min():5.2f}" for k in r))
