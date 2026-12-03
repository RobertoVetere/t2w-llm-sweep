import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s603')
from t2w_base import fault_orders
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('/tmp/wsp15/OR_opus_s603/cases.npz'); X=d['X']; R=d['rpm']
o=fault_orders(); print(o)
bands=[(500,1500),(1000,3000),(2000,4000),(3000,6000),(6000,10000),(10000,16000),(2000,15000)]
for i in range(6):
  fr=R[i]/60; x=X[i,0].astype(float)
  out=[]
  for lo,hi in bands:
    y=sosfiltfilt(butter(4,[lo,hi],'band',fs=48000,output='sos'),x)
    e=np.abs(hilbert(y)); e-=e.mean()
    S=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    m=(f>0.2*fr)&(f<15*fr); med=np.median(S[m])
    def pk(order):
      f0=order*fr; k=(np.abs(f-f0)<=0.01*f0+0.3); return S[k].max()/med
    out.append(' '.join(f'{pk(k*o[c]):4.1f}' for c,k in [('bpfo',1),('bpfo',2),('bpfi',1),('bsf',2),('ftf',1)]))
  print(i, ' | '.join(out))
