import numpy as np, t2w_base as T
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
o=T.fault_orders(); fr=500/60
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(5000,9000),(6000,10000),(9000,14000),(10000,16000),(14000,20000)]
for (a,b) in bands:
  sos=butter(4,[a,b],'band',fs=48000,output='sos')
  print('band',a,b)
  for i,x in enumerate(X):
    e=np.abs(hilbert(sosfiltfilt(sos,x))); e-=e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    sel=(f>2)&(f<200); med=np.median(E[sel])
    def pk(fc,tol): s=np.abs(f-fc)<=tol; return E[s].max()/med
    r=[pk(k*o['bpfo']*fr,0.02*k*o['bpfo']*fr+0.5) for k in (1,2,3)]
    ri=[pk(o['bpfi']*fr,0.02*o['bpfi']*fr+.5)]
    rb=[pk(2*o['bsf']*fr,0.02*2*o['bsf']*fr+.5)]
    print(i,'OR',np.round(r,1),'IR',np.round(ri,1),'2BSF',np.round(rb,1),'1x',round(pk(fr,0.5),1))
