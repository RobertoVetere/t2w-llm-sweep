import numpy as np, torch
from scipy.signal import butter,sosfiltfilt,hilbert
import t2w_base as t
d=np.load('cases.npz');X=d['X'][:,0];rpm=d['rpm'];print(rpm,d['y'])
o=t.fault_orders();print(o)
fs=48000
for band in [(1000,3000),(3000,6000),(6000,10000),(10000,16000)]:
  print(band)
  for i in range(6):
    fr=rpm[i]/60
    sos=butter(4,band,'bp',fs=fs,output='sos')
    y=sosfiltfilt(sos,X[i].astype(float));e=np.abs(hilbert(y));e-=e.mean()
    # decimate
    e=e[::16];f=fs/16
    S=np.abs(np.fft.rfft(e*np.hanning(len(e))));fq=np.fft.rfftfreq(len(e),1/f)
    med=np.median(S[(fq>2)&(fq<200)])
    def pk(order,tol=0.03):
      m=(abs(fq-order*fr)<tol*order*fr+0.5);return S[m].max()/med
    print(i,'kurt %.1f'%(((y-y.mean())**4).mean()/y.var()**2),' '.join('%s %.1f'%(k,pk(v)) for k,v in [('ftf',o['ftf']),('2ftf',2*o['ftf']),('1x',1),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf']),('bpfo',o['bpfo']),('bpfi',o['bpfi'])]))
