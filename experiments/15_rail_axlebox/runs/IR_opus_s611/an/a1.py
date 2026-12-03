import numpy as np, scipy.signal as ss
d=np.load('cases.npz');X=d['X'][:,0].astype(float)
fs=48000; fr=500/60
o={'bpfi':8.8149,'bpfo':6.1851,'bsf':2.7008,'ftf':0.4123}
# PSD
for i in range(6):
    f,P=ss.welch(X[i],fs,nperseg=4096)
    bands=[(500,2000),(2000,5000),(5000,10000),(10000,15000),(15000,22000)]
    print(i,[f"{10*np.log10(P[(f>=a)&(f<b)].mean()):.1f}" for a,b in bands])
def envspec(x,lo,hi):
    b,a=ss.butter(4,[lo/(fs/2),hi/(fs/2)],'band'); y=ss.filtfilt(b,a,x)
    e=np.abs(ss.hilbert(y)); e-=e.mean()
    E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
    f=np.fft.rfftfreq(len(e),1/fs); return f,E
for lo,hi in [(500,2000),(2000,5000),(5000,10000),(10000,15000),(15000,22000)]:
  print('band',lo,hi)
  for i in range(6):
    f,E=envspec(X[i],lo,hi); m=(f>1)&(f<150); med=np.median(E[m])
    def pk(fc,tol=0.01):
        s=(np.abs(f-fc)<=tol*fc+0.5); return E[s].max()/med
    print(i,' '.join(f"{n}:{pk(fr*v):.1f}" for n,v in [('1x',1),('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('2bsf',2*o['bsf']),('bsf',o['bsf'])]))
