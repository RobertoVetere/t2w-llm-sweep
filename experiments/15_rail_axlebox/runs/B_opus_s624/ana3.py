import numpy as np, scipy.signal as ss, t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); o=tb.fault_orders()
fs=48000; fr=500/60
fam={'ftf':[o['ftf'],2*o['ftf']],'2bsf':[2*o['bsf'],2*o['bsf']-o['ftf'],2*o['bsf']+o['ftf'],4*o['bsf']],'bsf':[o['bsf']],
     'bpfo':[o['bpfo'],2*o['bpfo'],3*o['bpfo']],'bpfi':[o['bpfi'],o['bpfi']-1,o['bpfi']+1,2*o['bpfi']],'1x':[1,2]}
for i in range(6):
  print('case',i)
  for lo,hi in [(2000,5000),(5000,9000),(9000,14000),(14000,20000)]:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs); e=np.abs(ss.hilbert(ss.filtfilt(b,a,X[i])))
    e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/fs)
    med=np.median(E[(fe>0.2*fr)&(fe<12*fr)]); 
    out=[]
    for n,hs in fam.items():
      rs=[]
      for h in hs:
        f0=h*fr; tol=0.015*f0+0.25; rs.append(E[np.abs(fe-f0)<=tol].max()/med)
      out.append('%s=%s'%(n,'/'.join('%.1f'%r for r in rs)))
    print('  ',lo,hi,' '.join(out))
