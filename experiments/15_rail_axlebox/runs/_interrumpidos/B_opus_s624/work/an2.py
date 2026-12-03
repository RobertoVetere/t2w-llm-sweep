import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/B_opus_s624')
import t2w_base as b
from scipy.signal import firwin, lfilter, hilbert
d=np.load('/tmp/wsp15/B_opus_s624/cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; o=b.fault_orders(); fr=500/60
for lo,hi in [(2000,6000),(6000,10000),(10000,16000)]:
    h=firwin(511,[lo,hi],pass_zero=False,fs=fs)
    print('band',lo,hi)
    for i in range(6):
        y=lfilter(h,1,X[i]); e=np.abs(hilbert(y)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/fs)
        m=(f>1)&(f<15*fr); med=np.median(E[m]); Em=E.copy(); Em[~m]=0
        pk=[j for j in range(1,len(E)-1) if m[j] and E[j]>=E[j-1] and E[j]>=E[j+1]]
        pk=sorted(pk,key=lambda j:-E[j])[:10]
        print(i,' '.join(f'{f[j]:.2f}({f[j]/fr:.3f}x,{E[j]/med:.1f})' for j in sorted(pk)))
