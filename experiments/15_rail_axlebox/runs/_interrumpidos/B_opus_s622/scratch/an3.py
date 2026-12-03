import numpy as np,t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0].astype(float);fs=48000;fr=500/60
o=t.fault_orders();ftf=o['ftf'];bsf=o['bsf'];bpfo=o['bpfo'];bpfi=o['bpfi']
def env_spec(x,lo,hi):
  sos=butter(4,[lo,hi],'bp',fs=fs,output='sos')
  e=np.abs(hilbert(sosfiltfilt(sos,x)));e=e-e.mean()
  E=np.abs(np.fft.rfft(e*np.hanning(len(e))));fe=np.fft.rfftfreq(len(e),1/fs);return fe,E
def r(fe,E,med,order,tol=0.015):
  f0=order*fr;m=np.abs(fe-f0)<=tol*f0+0.25;return E[m].max()/med
for lo,hi in [(1000,2000),(2000,3000),(3000,4500),(4500,6000),(6000,8000),(8000,10000),(10000,13000),(13000,17000),(17000,22000)]:
  print('band',lo,hi)
  for i in range(6):
    fe,E=env_spec(X[i],lo,hi);sel=(fe>=0.2*fr)&(fe<=30*fr);med=np.median(E[sel])
    sb=[r(fe,E,med,2*bsf+k*ftf) for k in (-2,-1,0,1,2)]
    print(i,'ftf %.1f 2ftf %.1f 1x %.1f | 2bsf+kftf %s | bpfo %.1f %.1f  bpfo+-ftf %.1f %.1f | bpfi %.1f %.1f+-1 %.1f %.1f'%(r(fe,E,med,ftf),r(fe,E,med,2*ftf),r(fe,E,med,1),' '.join('%.1f'%v for v in sb),r(fe,E,med,bpfo),r(fe,E,med,2*bpfo),r(fe,E,med,bpfo-ftf),r(fe,E,med,bpfo+ftf),r(fe,E,med,bpfi),r(fe,E,med,bpfi-1),r(fe,E,med,bpfi+1),r(fe,E,med,2*bpfi)))
