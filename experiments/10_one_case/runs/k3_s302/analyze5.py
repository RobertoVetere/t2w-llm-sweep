# For each case: band 10-16k and 11-13k -> sub-window kurtosis (repeatability of impacts),
# envelope spectrum peaks (orders), and spacing of envelope peaks.
import numpy as np, t2w_base as tb
from scipy.stats import kurtosis
from scipy.signal import hilbert
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(8):
    x=X[i].astype(float); fr=rpm[i]/60
    for lo,hi in [(10000,16000),(11000,13000)]:
        b=np.convolve(x,tb.bandpass(lo,hi,511),'valid')
        sub=[kurtosis(s) for s in np.array_split(b,8)]
        e=np.abs(hilbert(b)); e=e-e.mean()
        n=len(e); E=np.abs(np.fft.rfft(e*np.hanning(n))); f=np.fft.rfftfreq(n,1/48000)
        m=(f>5)&(f<600); Ef=E[m]; ff=f[m]; zz=(Ef-Ef.mean())/Ef.std()
        top=np.argsort(zz)[::-1][:8]
        print(i,y[i],(lo,hi),"subkurt",np.round(sub,1)," top env",[f"{ff[j]/fr:.2f}x:{zz[j]:.1f}" for j in top])
print({k:round(v,3) for k,v in o.items()})
