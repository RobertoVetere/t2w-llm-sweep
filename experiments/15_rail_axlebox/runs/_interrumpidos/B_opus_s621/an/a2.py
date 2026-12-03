import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; fr=500/60
o=dict(ftf=0.4123,bsf=2.7008,bsf2=5.4016,bpfo=6.1851,bpfi=8.8149)
bands=[(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,22000),(2000,15000)]
for lo,hi in bands:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs)
    print('band',lo,hi)
    for i in range(6):
        y=ss.filtfilt(b,a,X[i]); e=np.abs(ss.hilbert(y)); e=e-e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fq=np.fft.rfftfreq(len(e),1/fs)
        m=(fq>1)&(fq<120); med=np.median(E[m])
        s=[]
        for k,v in o.items():
            for h in (1,2,3):
                f0=h*v*fr; j=np.where(np.abs(fq-f0)<=0.01*f0+0.3)[0]
                s.append('%s%d:%.1f'%(k,h,E[j].max()/med))
        print(' ',i,' '.join(s))
