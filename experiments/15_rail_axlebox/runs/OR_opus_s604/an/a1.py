import numpy as np, scipy.signal as ss
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz'); X=d['X'][:,0].astype(float)
fs=48000
# PSD in bands
f,P=ss.welch(X,fs,nperseg=4096)
edges=[0,500,1000,2000,3000,4000,6000,8000,10000,12000,16000,20000,24000]
print('band power dB')
for i in range(6):
  print(i,' '.join('%6.1f'%(10*np.log10(P[i,(f>=a)&(f<b)].sum())) for a,b in zip(edges[:-1],edges[1:])))
fr=500/60; bpfo=6.185092*fr
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(5000,10000),(6000,10000),(10000,16000),(16000,22000)]
for lo,hi in bands:
  b,a=ss.butter(4,[lo,hi],'bandpass',fs=fs)
  print('band',lo,hi)
  for i in range(6):
    y=ss.filtfilt(b,a,X[i]); e=np.abs(ss.hilbert(y)); e-=e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/fs)
    sel=(fe>2)&(fe<200); med=np.median(E[sel])
    def pk(f0,tol):
      m=(np.abs(fe-f0)<=tol); j=np.argmax(E*m); return fe[j],E[j]/med
    out=[]
    for h in [1,2,3]:
      ff,v=pk(h*bpfo,0.02*h*bpfo+0.5); out.append('%.2f:%.1f'%(ff/fr,v))
    ff,v=pk(fr,0.3); out.append('1x %.1f'%v)
    ff,v=pk(50,0.3); out.append('50Hz %.1f'%v)
    print(' ',i,' '.join(out))
