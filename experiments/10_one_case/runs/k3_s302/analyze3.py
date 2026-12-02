import numpy as np, t2w_base as tb
from scipy.signal import hilbert, welch
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(8):
    x=X[i].astype(float)
    out=[]
    for lo,hi in tb.BANDS:
        b=np.convolve(x,tb.bandpass(lo,hi),'valid'); e=np.abs(b)
        # avg-pooled |b| as in net
        L=len(e)//32; ep=e[:L*32].reshape(L,32).mean(1)
        out.append(f"{ep.std()/ep.mean():.2f}")
    f,P=welch(x,48000,nperseg=4096)
    top=np.argsort(P)[::-1][:6]
    print(i,y[i],"envCV",out," spec peaks", [int(f[j]) for j in top])
# Rayleigh-ish reference by simulation of white gaussian noise
rng=np.random.default_rng(0); x=rng.standard_normal(24000)
r=[]
for lo,hi in tb.BANDS:
    b=np.convolve(x,tb.bandpass(lo,hi),'valid'); e=np.abs(b); L=len(e)//32; ep=e[:L*32].reshape(L,32).mean(1); r.append(f"{ep.std()/ep.mean():.2f}")
print("white noise envCV",r)
