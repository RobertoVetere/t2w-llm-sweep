import numpy as np
from t2w_base import *
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders(); print(o)
for i in range(20):
  fr=r[i]/60
  x=X[i]-X[i].mean()
  for lo,hi in [(1000,3000),(3000,6000)]:
    s=sosfiltfilt(butter(4,[lo,hi],'band',fs=FS,output='sos'),x)
    e=np.abs(hilbert(s)); e-=e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/FS)
    m=(f>5)&(f<600); Em=E[m]; fm=f[m]
    z=(Em-Em.mean())/Em.std()
    top=np.argsort(z)[::-1][:6]
    print(i,y[i],lo,' '.join(f'{fm[k]/fr:.2f}x:{z[k]:.1f}' for k in top))
