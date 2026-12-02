import numpy as np, sys
sys.path.insert(0,'.')
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm, X.std(1), np.abs(X).max(1))
o=fault_orders(); print(o)
from scipy.signal import butter,sosfiltfilt,hilbert
for i in range(6):
    fr=rpm[i]/60
    for lo,hi in [(500,1500),(1000,3000),(2000,4000),(3000,6000),(6000,10000)]:
        s=sosfiltfilt(butter(4,[lo,hi],'bp',fs=FS,output='sos'),X[i])
        e=np.abs(hilbert(s)); e-=e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
        f=np.fft.rfftfreq(len(e),1/FS)
        m=(f>5)&(f<600); mu,sd=E[m].mean(),E[m].std()
        def z(o_): 
            j=np.abs(f-o_*fr)<=0.01*o_*fr+1; return (E[j].max()-mu)/sd
        top=f[m][np.argsort(E[m])[::-1][:6]]
        print(i,y[i],(lo,hi),'kurt %.1f'%(((s-s.mean())**4).mean()/s.var()**2),
          ' '.join('%s=%.1f'%(k,z(v)) for k,v in [('ftf',o['ftf']),('1x',1),('bsf',o['bsf']),('2bsf',2*o['bsf']),('bpfo',o['bpfo']),('bpfi',o['bpfi'])]), (top/fr).round(2))
