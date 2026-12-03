import numpy as np
from scipy import signal
import sys
sys.path.insert(0,'.')
import t2w_base as tb
o=tb.fault_orders();print(o)
d=np.load('cases.npz');X=d['X'][:,0].astype(float)
fs=48000;fr=500/60
bands=[(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,20000)]
for i in range(6):
    x=X[i]
    print('case',i)
    for lo,hi in bands:
        b,a=signal.butter(4,[lo,hi],'bandpass',fs=fs)
        y=signal.filtfilt(b,a,x); e=np.abs(signal.hilbert(y))
        e=e-e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e))));f=np.fft.rfftfreq(len(e),1/fs)
        m=(f>2)&(f<400); med=np.median(E[m])
        def pk(f0,tol=0.6):
            s=(np.abs(f-f0)<=tol);return E[s].max()/med
        out=[]
        for name,mult in [('fr',1),('2fr',2),('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('bpfo',o['bpfo']),('2bsf',2*o['bsf']),('ftf',o['ftf'])]:
            out.append('%s=%.1f'%(name,pk(mult*fr)))
        print(' ',lo,hi,' '.join(out))
