import numpy as np, t2w_base as tb
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); rpm=d['rpm']
o=tb.fault_orders()
bands=[(1000,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000),(8000,12000),(10000,16000),(16000,22000)]
for i in range(6):
    fr=rpm[i]/60; print('case',i)
    for lo,hi in bands:
        sos=butter(4,[lo,hi],'bandpass',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,X[i]))); e-=e.mean()
        S=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
        sel=(f>0.2*fr)&(f<15*fr); med=np.median(S[sel])
        def pk(order):
            fo=order*fr; m=np.abs(f-fo)<=max(0.01*fo,0.3); return S[m].max()/med
        r=[pk(k*o['bpfi']) for k in (1,2,3)]+[pk(o['bpfi']-1),pk(o['bpfi']+1)]+[pk(k) for k in (1,2,3)]+[pk(o['bpfo']),pk(2*o['bsf']),pk(o['bsf'])]
        print('  %5d-%5d'%(lo,hi),' '.join('%6.1f'%v for v in r))
