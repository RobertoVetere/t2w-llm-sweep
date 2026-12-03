import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/IR_opus_s615')
from scipy.signal import firwin, lfilter, hilbert
import t2w_base as tb
d=np.load('/tmp/wsp15/IR_opus_s615/cases.npz'); X=d['X'][:,0]; rpm=d['rpm']
o=tb.fault_orders(); print(o)
FS=48000
bands=[(500,1000),(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]
for i in range(6):
    fr=rpm[i]/60
    # band energy
    S=np.abs(np.fft.rfft(X[i]))**2; f=np.fft.rfftfreq(len(X[i]),1/FS)
    print('case',i,'band energy', [f"{S[(f>=lo)&(f<hi)].sum()/S.sum():.3f}" for lo,hi in bands])
    for lo,hi in bands[1:]:
        h=firwin(511,[lo,hi],pass_zero=False,fs=FS); y=lfilter(h,1,X[i])[511:]
        e=np.abs(hilbert(y)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/FS)
        def snr(mult):
            f0=mult*fr; k=np.argmin(abs(fe-f0)); w=max(2,int(0.01*f0/(fe[1])))
            pk=E[k-w:k+w+1].max(); loc=np.median(E[(fe>f0-3*fr)&(fe<f0+3*fr)])
            return pk/loc
        print(f'  {lo}-{hi}: kurt {((y-y.mean())**4).mean()/y.var()**2:6.1f} 1x {snr(1):5.1f} 2x {snr(2):5.1f} 3x {snr(3):5.1f} BPFI {snr(o["bpfi"]):5.1f} 2BPFI {snr(2*o["bpfi"]):5.1f} 3BPFI {snr(3*o["bpfi"]):5.1f} BPFI-1 {snr(o["bpfi"]-1):5.1f} BPFI+1 {snr(o["bpfi"]+1):5.1f} BPFO {snr(o["bpfo"]):5.1f} 2BPFO {snr(2*o["bpfo"]):5.1f} 2BSF {snr(2*o["bsf"]):5.1f} BSF {snr(o["bsf"]):5.1f} FTF {snr(o["ftf"]):5.1f}')
