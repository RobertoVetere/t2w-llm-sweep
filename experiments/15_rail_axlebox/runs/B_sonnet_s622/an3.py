import numpy as np
from scipy.signal import butter,sosfiltfilt,hilbert
import t2w_base as t
d=np.load('cases.npz'); X=d['X'][:,0]; fr=500/60; o=t.fault_orders()
def env(x,lo,hi):
    s=butter(4,[lo,hi],'bandpass',fs=48000,output='sos'); y=hilbert(sosfiltfilt(s,x)); return np.abs(y)
def spec(e):
    e=e-e.mean(); e=e[::16]; n=len(e); S=np.abs(np.fft.rfft(e*np.hanning(n)))/n; f=np.fft.rfftfreq(n,16/48000); return f,S
for band in [(1000,3000),(3000,6000),(6000,10000),(10000,16000)]:
  print(band)
  for i in range(6):
    f,S=spec(env(X[i],*band)); 
    med=np.median(S[(f>5)&(f<200)])
    def pk(fq,w=0.6):
        m=(abs(f-fq)<w); return S[m].max()/med
    print(i,' '.join(f"{n}:{pk(v*fr):.1f}" for n,v in [('1x',1),('ftf',o['ftf']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bpfi',o['bpfi']),('bpfo-ftf',o['bpfo']-o['ftf']),('bpfo+ftf',o['bpfo']+o['ftf']),('bpfo-1',o['bpfo']-1),('bpfo+1',o['bpfo']+1)]))
