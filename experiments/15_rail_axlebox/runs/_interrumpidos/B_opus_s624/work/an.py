import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/B_opus_s624')
import t2w_base as b
from scipy.signal import firwin, lfilter, hilbert
d=np.load('/tmp/wsp15/B_opus_s624/cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; o=b.fault_orders(); fr=500/60
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]
targets={'ftf':o['ftf'],'2ftf':2*o['ftf'],'1x':1,'bsf':o['bsf'],'2bsf':2*o['bsf'],'2bsf-ftf':2*o['bsf']-o['ftf'],'2bsf+ftf':2*o['bsf']+o['ftf'],'bsf-ftf':o['bsf']-o['ftf'],'bsf+ftf':o['bsf']+o['ftf'],'4bsf':4*o['bsf'],'bpfo':o['bpfo'],'bpfi':o['bpfi'],'2bpfo':2*o['bpfo']}
for lo,hi in bands:
    h=firwin(511,[lo,hi],pass_zero=False,fs=fs)
    print('band',lo,hi)
    for i in range(6):
        y=lfilter(h,1,X[i]); e=np.abs(hilbert(y)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/fs)
        m=(f>1)&(f<12.5*fr); med=np.median(E[m]); 
        row=[]
        for k,v in targets.items():
            f0=v*fr; sel=np.abs(f-f0)<=0.01*f0+0.3
            row.append(f'{k}:{E[sel].max()/med:4.1f}')
        print(i, f'rms={y.std():.4f}', ' '.join(row))
