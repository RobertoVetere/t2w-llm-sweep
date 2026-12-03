import numpy as np, scipy.signal as ss
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); rpm=d['rpm']
o=tb.fault_orders(); fs=48000; fr=500/60
for i in [0,1,4]:
  for lo,hi in [(500,2000),(2000,5000),(5000,10000),(10000,16000)]:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs); yb=ss.filtfilt(b,a,X[i])
    env=np.abs(ss.hilbert(yb)); env=env-env.mean()
    N=len(env)*4
    S=np.abs(np.fft.rfft(env*np.hanning(len(env)),N)); f=np.fft.rfftfreq(N,1/fs)
    sel=(f>1)&(f<120); med=np.median(S[sel])
    idx=np.where(sel)[0]; pk,_=ss.find_peaks(S[idx]); pk=idx[pk]
    top=pk[np.argsort(S[pk])[::-1][:10]]
    print(i,lo,hi,' '.join(f'{f[j]:.2f}({f[j]/fr:.3f}x,{S[j]/med:.1f})' for j in sorted(top)))
