import numpy as np, t2w_base as T
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=T.fault_orders(); fr=500/60
bands=[(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,22000),(2000,15000)]
for (a,b) in bands:
  sos=butter(4,[a,b],'bandpass',fs=48000,output='sos')
  print('band',a,b)
  for i in range(6):
    x=sosfiltfilt(sos,X[i,0].astype(float)); e=np.abs(hilbert(x)); e-=e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    m=(f>2)&(f<200); med=np.median(E[m])
    def pk(f0):
      k=np.abs(f-f0)<=max(0.01*f0,0.5); return E[k].max()/med
    s=[pk(h*o['bpfo']*fr) for h in (1,2,3)]+[pk(o['bpfi']*fr),pk(2*o['bsf']*fr),pk(o['ftf']*fr),pk(fr),pk(3*fr),pk(6*fr)]
    print(' ',i,y[i],' '.join(f'{v:5.1f}' for v in s))
