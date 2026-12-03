import numpy as np,t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert,find_peaks
d=np.load('cases.npz');X=d['X'][:,0].astype(float);fs=48000;fr=500/60
o=t.fault_orders()
for lo,hi in [(2000,6000),(6000,10000)]:
  sos=butter(4,[lo,hi],'bp',fs=fs,output='sos')
  for i in [0,1]:
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));e=e-e.mean()
    N=len(e)*8;E=np.abs(np.fft.rfft(e*np.hanning(len(e)),N));fe=np.fft.rfftfreq(N,1/fs)
    sel=(fe>0.5)&(fe<130);med=np.median(E[sel])
    p,_=find_peaks(E[sel]/med,height=4,distance=8)
    print(lo,hi,i,[(round(fe[sel][j]/fr,3),round(E[sel][j]/med,1)) for j in p])
print({k:v for k,v in o.items()}, '2bsf',2*o['bsf'])
