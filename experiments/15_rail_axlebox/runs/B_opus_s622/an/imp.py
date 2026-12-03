import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); fr=500/60
for i in [0,1,4]:
  x=X[i]
  for lo,hi in [(2000,4000),(6000,10000),(10000,16000)]:
    b,a=ss.butter(4,[lo,hi],'bandpass',fs=48000); y=ss.filtfilt(b,a,x)
    e=np.abs(ss.hilbert(y))
    thr=np.median(e)*8
    pk,_=ss.find_peaks(e,height=thr,distance=48*5)
    t=pk/48000
    print(i,lo,hi,'n',len(pk),'times',np.round(t[:25],4))
    if len(pk)>1: print('   dt(ms)',np.round(np.diff(t)[:25]*1000,1), 'heights/med', np.round(e[pk][:25]/np.median(e),1))
