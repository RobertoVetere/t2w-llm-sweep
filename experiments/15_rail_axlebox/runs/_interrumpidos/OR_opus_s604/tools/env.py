import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s604')
import t2w_base as b
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz'); X=d['X']
o=b.fault_orders(); fr=500/60
targets={'BPFO':o['bpfo'],'BPFI':o['bpfi'],'BSF':o['bsf'],'2BSF':2*o['bsf'],'FTF':o['ftf'],'1x':1}
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(5000,10000),(6000,10000),(10000,16000),(16000,22000)]
for lo,hi in bands:
  print('band',lo,hi)
  for i in range(6):
    x=X[i,0].astype(float)
    sos=butter(4,[lo,hi],'bp',fs=48000,output='sos')
    e=np.abs(hilbert(sosfiltfilt(sos,x))); e-=e.mean()
    S=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),1/48000)
    m=(f>2)&(f<200); med=np.median(S[m])
    out=[]
    for k,v in [('BPFO',1),('BPFO',2),('BPFO',3),('BPFI',1),('2BSF',1),('BSF',1)]:
      f0=targets[k]*v*fr; idx=np.abs(f-f0)<=0.01*f0+0.3
      out.append('%s%d=%.1f'%(k,v,S[idx].max()/med))
    print(' ',i,' '.join(out))
