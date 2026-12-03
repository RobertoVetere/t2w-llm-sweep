import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; fr=500/60
def env_spec(x,lo,hi):
    b,a=ss.butter(4,[lo,hi],'band',fs=fs)
    y=ss.filtfilt(b,a,x); e=np.abs(ss.hilbert(y)); e=e-e.mean()
    N=len(e)*4
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)),N)); fq=np.fft.rfftfreq(N,1/fs)
    return fq,E
for i in [0,1,5]:
  for lo,hi in [(1000,3000),(6000,10000)]:
    fq,E=env_spec(X[i],lo,hi); m=(fq>1)&(fq<150); med=np.median(E[m])
    pk,_=ss.find_peaks(E*m, height=3.5*med)
    print(i,lo,hi,[(round(fq[p],2),round(fq[p]/fr,3),round(E[p]/med,1)) for p in pk])
