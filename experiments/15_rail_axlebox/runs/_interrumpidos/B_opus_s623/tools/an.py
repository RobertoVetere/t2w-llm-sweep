import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'/tmp/wsp15/B_opus_s623'); import t2w_base as b
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz'); X=d['X']; FS=48000
o=b.fault_orders(); fr=500/60
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]
for i in range(6):
    x=X[i,0].astype(float)
    f,P=ss.welch(x,FS,nperseg=8192)
    print('case',i,'PSD band energy:',' '.join('%.1e'%P[(f>=lo)&(f<hi)].sum() for lo,hi in bands))
    for lo,hi in bands:
        sos=ss.butter(4,[lo,hi],'bandpass',fs=FS,output='sos')
        e=np.abs(ss.hilbert(ss.sosfiltfilt(sos,x)))
        e=e-e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
        fe=np.fft.rfftfreq(len(e),1/FS)
        m=(fe>=0.2*fr)&(fe<=12*fr); med=np.median(E[m])
        def pk(order):
            f0=order*fr; k=np.abs(fe-f0)<=0.02*f0+0.25
            return E[k].max()/med
        print('  %5d-%5d ftf %.1f 2ftf %.1f bsf %.1f 2bsf %.1f 4bsf %.1f bpfo %.1f bpfi %.1f 1x %.1f 3x %.1f'%(lo,hi,pk(o['ftf']),pk(2*o['ftf']),pk(o['bsf']),pk(2*o['bsf']),pk(4*o['bsf']),pk(o['bpfo']),pk(o['bpfi']),pk(1),pk(3)))
