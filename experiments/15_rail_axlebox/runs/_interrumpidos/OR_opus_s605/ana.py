import numpy as np, t2w_base as tb
from scipy.signal import firwin, filtfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0]; y=d['y']; rpm=d['rpm']
print(y,rpm, X.std(1), np.abs(X).max(1))
o=tb.fault_orders(); print(o)
for b in [(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,22000),(2000,15000)]:
  print('band',b)
  h=firwin(511,b,pass_zero=False,fs=48000)
  for i in range(6):
    s=filtfilt(h,1,X[i]); e=np.abs(s); e=e-e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
    f=np.fft.rfftfreq(len(e),1/48000); fr=rpm[i]/60
    sel=(f>0.2*fr)&(f<12*fr); med=np.median(E[sel])
    def pk(order):
      f0=order*fr; m=np.abs(f-f0)<=0.01*f0+0.3
      return E[m].max()/med
    print(i,y[i],'rms %.3g'%s.std(),'kurt %.2f'%(((s-s.mean())**4).mean()/s.var()**2),' '.join('%s%d=%.1f'%(k,n,pk(n*o[k])) for k in ['bpfo','bpfi','bsf','ftf'] for n in [1,2,3]), '1x=%.1f'%pk(1))
