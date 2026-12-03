import numpy as np, scipy.signal as ss
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
o=tb.fault_orders(); fs=48000; fr=500/60; T=4.0
tg={'ftf':o['ftf'],'2ftf':2*o['ftf'],'1x':1,'bsf':o['bsf'],'2bsf':2*o['bsf'],'4bsf':4*o['bsf'],'bpfo':o['bpfo'],'2bpfo':2*o['bpfo'],'bpfo-f':o['bpfo']-o['ftf'],'bpfo+f':o['bpfo']+o['ftf'],'bpfi':o['bpfi'],'2bpfi':2*o['bpfi'],'bpfi-1':o['bpfi']-1,'bpfi+1':o['bpfi']+1, '2bsf-f':2*o['bsf']-o['ftf'],'2bsf+f':2*o['bsf']+o['ftf']}
for i in range(6):
  print('case',i)
  for lo,hi in [(500,2000),(2000,5000),(5000,10000),(10000,16000),(16000,22000)]:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs); yb=ss.filtfilt(b,a,X[i])
    env=np.abs(ss.hilbert(yb)); env=env-env.mean()
    N=len(env)*2
    S=np.abs(np.fft.rfft(env*np.hanning(len(env)),N)); f=np.fft.rfftfreq(N,1/fs)
    out=[]
    for n,m in tg.items():
      f0=m*fr; tol=max(0.02*f0,1/T)
      W=max(8*tol, 2.0)
      pk=S[np.abs(f-f0)<=tol].max(); ring=S[(np.abs(f-f0)<=W)&(np.abs(f-f0)>2*tol)]
      out.append(f'{n}={pk/np.median(ring):.1f}')
    print(f'  {lo}-{hi}',' '.join(out))
