# Envelope (10-16 kHz) spectrum z at ball-related orders, and envelope autocorrelation peaks (lags in shaft revs / ball periods)
import numpy as np, t2w_base as tb
from scipy.signal import hilbert
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
orders={'FTF':o['ftf'],'BSF':o['bsf'],'2BSF':2*o['bsf'],'BSF-FTF':o['bsf']-o['ftf'],'BSF+FTF':o['bsf']+o['ftf'],'2BSF-FTF':2*o['bsf']-o['ftf'],'2BSF+FTF':2*o['bsf']+o['ftf'],'4BSF':4*o['bsf'],'1x':1,'2x':2}
for i in range(8):
    x=X[i].astype(float); fr=rpm[i]/60
    b=np.convolve(x,tb.bandpass(10000,16000,511),'valid')
    e=np.abs(hilbert(b)); e=e-e.mean(); n=len(e)
    E=np.abs(np.fft.rfft(e*np.hanning(n),8*n)); f=np.fft.rfftfreq(8*n,1/48000)
    m=(f>5)&(f<600); mu,sd=E[m].mean(),E[m].std()
    s=[]
    for k,v in orders.items():
        f0=v*fr; w=np.abs(f-f0)<=0.01*f0+1
        s.append(f"{k}:{(E[w].max()-mu)/sd:.1f}")
    # envelope autocorr
    ac=np.correlate(e[:12000],e[:12000],'full')[11999:]; ac/=ac[0]
    lag=np.arange(len(ac))/48000
    pk=[]
    for k,v in [('1/2BSF',1/(2*o['bsf']*fr)),('1/BSF',1/(o['bsf']*fr)),('1rev',1/fr),('1/FTF',1/(o['ftf']*fr))]:
        w=np.abs(lag-v)<0.03*v; pk.append(f"{k}:{ac[w].max():.2f}")
    print(i,y[i]," ".join(s),"|",*pk)
