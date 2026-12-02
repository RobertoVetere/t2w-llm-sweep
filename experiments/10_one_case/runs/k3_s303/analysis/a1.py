import numpy as np, sys
sys.path.insert(0,'.')
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
o=fault_orders(); print(o)
from scipy.signal import firwin, lfilter, hilbert
for i in range(8):
    fr=rpm[i]/60
    x=X[i]-X[i].mean()
    print(f"\n#{i} y={y[i]} rms={x.std():.3f} kurt={((x-x.mean())**4).mean()/x.var()**2:.2f}")
    for lo,hi in BANDS:
        h=bandpass(lo,hi); xb=np.convolve(x,h,'valid'); e=np.abs(xb)
        e=e[:len(e)//32*32].reshape(-1,32).mean(1); e=e-e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)),n=len(e)*4)); f=np.fft.rfftfreq(len(e)*4,1/1500)
        m=(f>=5)&(f<=600); z=(E-E[m].mean())/E[m].std()
        def zat(o_):
            f0=o_*fr; s=np.abs(f-f0)<=0.01*f0+1; return z[s].max()
        top=np.argsort(-z*m)[:5]
        print(f" {lo}-{hi} kurt={((xb)**4).mean()/xb.var()**2:.1f} FTF {zat(o['ftf']):.1f} 2FTF {zat(2*o['ftf']):.1f} BSF {zat(o['bsf']):.1f} 2BSF {zat(2*o['bsf']):.1f} 4BSF {zat(4*o['bsf']):.1f} BPFO {zat(o['bpfo']):.1f} BPFI {zat(o['bpfi']):.1f} 1x {zat(1):.1f} | top", [(round(f[t]/fr,2),round(z[t],1)) for t in top])
