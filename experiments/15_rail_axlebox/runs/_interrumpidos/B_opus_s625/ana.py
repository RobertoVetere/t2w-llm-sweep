import numpy as np, scipy.signal as ss
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); y=d['y']; rpm=d['rpm']
print(y,rpm)
o=tb.fault_orders(); print(o)
fs=48000
for i in range(6):
    x=X[i]; fr=rpm[i]/60
    print('case',i,'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    # band kurtosis
    for lo,hi in [(500,2000),(2000,5000),(5000,10000),(10000,16000),(16000,22000)]:
        b,a=ss.butter(4,[lo,hi],'band',fs=fs); yb=ss.filtfilt(b,a,x)
        k=((yb)**4).mean()/yb.var()**2
        env=np.abs(ss.hilbert(yb)); env-=env.mean()
        S=np.abs(np.fft.rfft(env*np.hanning(len(env))))
        f=np.fft.rfftfreq(len(env),1/fs)
        sel=(f>1)&(f<200); med=np.median(S[sel])
        def amp(fq): 
            j=np.argmin(abs(f-fq)); return S[j-2:j+3].max()/med
        names={'ftf':o['ftf'],'1x':1,'bsf':o['bsf'],'2bsf':2*o['bsf'],'bpfo':o['bpfo'],'bpfi':o['bpfi'],'4bsf':4*o['bsf'],'2bpfo':2*o['bpfo']}
        print(f'  band {lo}-{hi} k={k:.2f} rms={yb.std():.3g}', ' '.join(f'{n}={amp(v*fr):.1f}' for n,v in names.items()))
