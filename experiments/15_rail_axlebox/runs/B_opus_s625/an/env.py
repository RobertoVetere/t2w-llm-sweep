import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'.')
import t2w_base as b
d=np.load('cases.npz'); X=d['X'][:,0]; rpm=d['rpm']
o=b.fault_orders(); fs=48000
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(5000,10000),(6000,10000),(8000,12000),(10000,16000),(16000,22000)]
targets={'ftf':o['ftf'],'1x':1,'bsf':o['bsf'],'2bsf':2*o['bsf'],'2bsf-ftf':2*o['bsf']-o['ftf'],'2bsf+ftf':2*o['bsf']+o['ftf'],'bsf-ftf':o['bsf']-o['ftf'],'bsf+ftf':o['bsf']+o['ftf'],'4bsf':4*o['bsf'],'bpfo':o['bpfo'],'2bpfo':2*o['bpfo'],'bpfi':o['bpfi'],'3x':3,'2x':2}
for lo,hi in bands:
  sos=ss.butter(4,[lo,hi],'bp',fs=fs,output='sos')
  print('band',lo,hi)
  for i in range(6):
    fr=rpm[i]/60
    e=np.abs(ss.hilbert(ss.sosfiltfilt(sos,X[i])))
    e=e-e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
    f=np.fft.rfftfreq(len(e),1/fs)
    m=(f>0.2*fr)&(f<12*fr)
    med=np.median(E[m])
    s=[]
    for k,v in targets.items():
      f0=v*fr; idx=np.abs(f-f0)<=0.005*f0+0.3
      s.append(f'{k}:{E[idx].max()/med:.1f}')
    print(i,' '.join(s))
