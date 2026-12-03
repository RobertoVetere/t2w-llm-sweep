import numpy as np, sys
from scipy.signal import butter, sosfiltfilt, hilbert
sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import t2w_base as tb
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz'); X=d['X']
o=tb.fault_orders(); print(o)
fr=500/60
bands=[(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,22000)]
targets={'FTF':o['ftf'],'2FTF':2*o['ftf'],'1x':1,'BSF':o['bsf'],'2BSF':2*o['bsf'],'4BSF':4*o['bsf'],'2BSF-FTF':2*o['bsf']-o['ftf'],'2BSF+FTF':2*o['bsf']+o['ftf'],'BPFO':o['bpfo'],'BPFI':o['bpfi'],'3BSF':3*o['bsf']}
for b in bands:
  sos=butter(4,b,'band',fs=48000,output='sos')
  print('band',b)
  for i in range(6):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i,0].astype(float))))
    e=e[::16]; e=e-e.mean()
    S=np.abs(np.fft.rfft(e*np.hanning(len(e)))); f=np.fft.rfftfreq(len(e),16/48000)
    m=(f>0.2*fr)&(f<12*fr); med=np.median(S[m])
    out=[]
    for k,v in targets.items():
      ff=v*fr; idx=np.abs(f-ff)<=max(0.3,0.01*ff)
      out.append(f'{k}:{S[idx].max()/med:5.1f}')
    print(' ',i,' '.join(out))
