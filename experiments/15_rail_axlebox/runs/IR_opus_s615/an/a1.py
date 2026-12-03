import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; o=tb.fault_orders(); fr=500/60
print(o)
# PSD
for i in range(6):
    f,P=ss.welch(X[i],fs,nperseg=4096)
    bands=[(0,500),(500,1000),(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,24000)]
    print(i,[f"{10*np.log10(P[(f>=a)&(f<b)].mean()):.1f}" for a,b in bands])
bands=tb.BANDS+[(2000,15000),(500,2000)]
for i in range(6):
    print('case',i)
    for lo,hi in bands:
        b,a=ss.butter(4,[lo,hi],'band',fs=fs); y=ss.filtfilt(b,a,X[i]); e=np.abs(ss.hilbert(y)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/fs)
        m=(fe>1)&(fe<150); med=np.median(E[m])
        def pk(order):
            f0=order*fr; s=(fe>f0*0.99-0.3)&(fe<f0*1.01+0.3); return E[s].max()/med
        print(f"  {lo}-{hi}: 1x {pk(1):5.1f} bpfi {pk(o['bpfi']):5.1f} bpfi-1 {pk(o['bpfi']-1):5.1f} bpfi+1 {pk(o['bpfi']+1):5.1f} 2bpfi {pk(2*o['bpfi']):5.1f} bpfo {pk(o['bpfo']):5.1f} 2bsf {pk(2*o['bsf']):5.1f} bsf {pk(o['bsf']):5.1f} ftf {pk(o['ftf']):5.1f} 3x {pk(3):5.1f}")
