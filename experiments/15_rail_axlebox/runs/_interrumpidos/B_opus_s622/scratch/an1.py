import numpy as np,t2w_base as t
from scipy.signal import butter,sosfiltfilt,welch,hilbert
d=np.load('cases.npz');X=d['X'][:,0].astype(float);fs=48000
f,P=welch(X,fs,nperseg=4096)
bands=[(500,1000),(1000,2000),(2000,4000),(4000,6000),(6000,8000),(8000,11000),(11000,15000),(15000,20000),(20000,23500)]
for lo,hi in bands:
  m=(f>=lo)&(f<hi);print(lo,hi,' '.join('%.2e'%P[i,m].sum() for i in range(6)))
o=t.fault_orders();fr=500/60
print('fr',fr)
for lo,hi in [(1000,3000),(2000,6000),(3000,6000),(6000,10000),(10000,16000),(16000,22000),(2000,15000)]:
  sos=butter(4,[lo,hi],'bp',fs=fs,output='sos')
  print('band',lo,hi)
  for i in range(6):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));e=e-e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e))));fe=np.fft.rfftfreq(len(e),1/fs)
    sel=(fe>1)&(fe<150);med=np.median(E[sel])
    def pk(order):
      f0=order*fr;m=np.abs(fe-f0)<=max(0.01*f0,0.3);return E[m].max()/med
    print(i,' '.join('%s=%.1f'%(k,pk(v)) for k,v in [('ftf',o['ftf']),('1x',1),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bpfi',o['bpfi']),('2ftf',2*o['ftf'])]))
