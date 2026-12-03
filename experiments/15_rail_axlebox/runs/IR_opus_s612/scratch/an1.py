import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt
d=np.load('cases.npz'); X=d['X'];y=d['y'];r=d['rpm']
o=t.fault_orders(); fr=500/60
bands=[(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,20000)]
for i in range(6):
  x=X[i,0].astype(float)
  print('case',i,'y',y[i])
  for lo,hi in bands:
    s=butter(4,[lo,hi],'bandpass',fs=48000,output='sos'); e=np.abs(sosfiltfilt(s,x))
    e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    m=(f>2)&(f<12*fr*1.2); med=np.median(E[m])
    def pk(fq,tol=None):
      tol=0.02*fq+0.3 if tol is None else tol
      mm=np.abs(f-fq)<=tol; return E[mm].max()/med
    s1=' '.join('%.1f'%pk(k*fr) for k in (1,2,3))
    si=' '.join('%.1f'%pk(k*o['bpfi']*fr) for k in (1,2,3))
    sb=' '.join('%.1f'%pk(o['bpfi']*fr+k*fr) for k in (-2,-1,1,2))
    so=' '.join('%.1f'%pk(k*o['bpfo']*fr) for k in (1,2,3))
    sbs=' '.join('%.1f'%pk(k*o['bsf']*fr) for k in (1,2,4))
    print('  %5d-%5d shaft[%s] bpfi[%s] sb[%s] bpfo[%s] bsf[%s]'%(lo,hi,s1,si,sb,so,sbs))
