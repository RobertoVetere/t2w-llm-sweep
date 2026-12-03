import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000
for i in [0,1,2]:
  for lo,hi in [(500,2000),(2000,6000),(6000,12000)]:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs); e=np.abs(ss.hilbert(ss.filtfilt(b,a,X[i])))
    e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/fs)
    m=(fe>1)&(fe<110); med=np.median(E[m])
    idx=np.where(m)[0]; pk=ss.find_peaks(E[idx])[0]; top=pk[np.argsort(E[idx][pk])[::-1][:12]]
    print(i,lo,hi,' '.join('%.2f(%.3fx):%.1f'%(fe[idx][k],fe[idx][k]/(500/60),E[idx][k]/med) for k in sorted(top)))
