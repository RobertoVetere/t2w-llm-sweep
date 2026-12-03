import numpy as np, t2w_base as tb
from scipy.signal import butter,sosfiltfilt
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
o=tb.fault_orders(); fr=500/60
bands=[(1000,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000),(8000,12000),(10000,16000),(16000,22000)]
for i in range(6):
  x=X[i]; print('case',i)
  for lo,hi in bands:
    y=sosfiltfilt(butter(4,[lo,hi],'band',fs=48000,output='sos'),x)
    e=np.abs(y); e=e-e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    sel=(f>2)&(f<300); med=np.median(E[sel])
    def pk(fo):
      m=np.abs(f-fo)<=0.01*fo+0.3; return E[m].max()/med
    r=[pk(k*o['bpfo']*fr) for k in (1,2,3)]+[pk(o['bpfi']*fr),pk(2*o['bsf']*fr),pk(fr)]
    # rank of strongest peaks
    print('  %5d-%5d OR1..3 %.1f %.1f %.1f  IR %.1f 2BSF %.1f 1x %.1f  max %.1f@%.2f'%(lo,hi,*r,E[sel].max()/med,f[sel][E[sel].argmax()]))
