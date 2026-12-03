import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
o=tb.fault_orders(); fr=500/60
print({k:round(v,4) for k,v in o.items()}, 'fr',fr)
bands=[(500,1500),(1500,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000),(10000,16000)]
for i,x in enumerate(X):
  print('== case',i)
  for lo,hi in bands:
    b,a=ss.butter(4,[lo,hi],'bandpass',fs=48000); y=ss.filtfilt(b,a,x)
    e=np.abs(ss.hilbert(y)); e=e-e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    m=(f>1)&(f<120); Em=E[m]; fm=f[m]; med=np.median(Em)
    idx=np.argsort(Em)[::-1][:8]
    print(' %5d-%5d'%(lo,hi), ' '.join('%.2f(%.2fx,%.1f)'%(fm[j],fm[j]/fr,Em[j]/med) for j in sorted(idx)))
