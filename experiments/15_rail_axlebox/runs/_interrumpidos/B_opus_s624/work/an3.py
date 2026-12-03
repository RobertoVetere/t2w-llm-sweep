import numpy as np, sys
from scipy.signal import firwin, lfilter, hilbert
d=np.load('/tmp/wsp15/B_opus_s624/cases.npz'); X=d['X'][:,0].astype(float)
fs=48000
for lo,hi in [(1000,3000),(3000,6000)]:
    h=firwin(511,[lo,hi],pass_zero=False,fs=fs)
    for i in range(6):
        y=lfilter(h,1,X[i]); e=np.abs(hilbert(y)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/fs)
        m=(f>0.5)&(f<60); med=np.median(E[(f>1)&(f<100)])
        print(lo,i,' '.join(f'{E[j]/med:.1f}' for j in range(4,36)))
