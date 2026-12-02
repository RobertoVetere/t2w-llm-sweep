# Local kurtosis: sub-windows of length = n_per x ball-impact period 1/(2 BSF fr); mean over sub-windows, per v1 band
import numpy as np, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
def lk(b,n):
    m=len(b)//n; s=b[:m*n].reshape(m,n); s=s-s.mean(1,keepdims=True)
    k=(s**4).mean(1)/(s**2).mean(1)**2-3; return k.mean(), np.median(k)
for nper in [1,2,4]:
    print("sub-window =",nper,"impact periods")
    for i in range(8):
        x=X[i].astype(float); fr=rpm[i]/60; n=int(round(nper*48000/(2*o['bsf']*fr)))
        r=[]
        for lo,hi in tb.BANDS:
            b=np.convolve(x,tb.bandpass(lo,hi),'valid'); r.append(lk(b,n))
        print(" ",i,y[i],n," ".join(f"{a:5.2f}/{m:5.2f}" for a,m in r))
