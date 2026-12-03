import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0];y=d['y'];rpm=d['rpm'];print(rpm,y)
o=t.fault_orders();print(o)
fs=48000
for band in [(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]:
  print(band)
  sos=butter(4,band,btype='band',fs=fs,output='sos')
  for i in range(6):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));e=e[::16];e=e-e.mean()
    n=len(e);S=np.abs(np.fft.rfft(e*np.hanning(n)))/n;f=np.fft.rfftfreq(n,16/fs)
    fr=rpm[i]/60
    def pk(m):
      mm=(np.abs(f-m*fr)<0.04*m*fr+0.3);return S[mm].max()
    med=np.median(S[(f>3)&(f<150)])
    print(i,y[i],' '.join(f"{k}:{pk(v)/med:.1f}" for k,v in [('1x',1),('ftf',o['ftf']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bpfi',o['bpfi'])]))
