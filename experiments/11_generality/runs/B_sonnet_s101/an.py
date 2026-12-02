import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm,fault_orders())
o=fault_orders()
for i in range(6):
    fr=rpm[i]/60
    x=X[i]; print(i,y[i],'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    for lo,hi in BANDS[:3]:
        h=bandpass(lo,hi); 
        import scipy.signal as s
        yb=np.convolve(x,h,'valid'); e=np.abs(s.hilbert(yb)); e=e-e.mean()
        sp=np.abs(np.fft.rfft(e*np.hanning(len(e))))/len(e); fq=np.fft.rfftfreq(len(e),1/FS)
        z=(sp-sp[(fq>5)&(fq<600)].mean())/sp[(fq>5)&(fq<600)].std()
        def zz(f):
            m=(abs(fq-f)<0.02*f+1); return z[m].max()
        print('  ',lo,'bandrms %.3f'%yb.std(),'env cv %.2f'%(e.std()/np.abs(s.hilbert(yb)).mean()),' '.join('%s %.1f'%(n,zz(m*fr)) for n,m in [('bsf',o['bsf']),('2bsf',2*o['bsf']),('3bsf',3*o['bsf']),('4bsf',4*o['bsf']),('bpfi',o['bpfi']),('bpfo',o['bpfo']),('1x',1),('2x',2)]))
