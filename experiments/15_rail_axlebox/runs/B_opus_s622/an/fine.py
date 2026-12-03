import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); fr=500/60
for i in range(6):
  x=X[i]
  for lo,hi in [(2000,6000),(6000,10000)]:
    b,a=ss.butter(4,[lo,hi],'bandpass',fs=48000); y=ss.filtfilt(b,a,x)
    e=np.abs(ss.hilbert(y)); e=e-e.mean()
    N=len(e)*4
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)),N)); f=np.fft.rfftfreq(N,1/48000)
    med=np.median(E[(f>1)&(f<150)])
    s=' '.join('%.0f'%(E[(f>=a)&(f<a+1)].max()/med) for a in range(30,60))
    print(i,lo,'30..59Hz:',s)
