import numpy as np
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(8):
    fr=rpm[i]/60
    print('== win',i,y[i],'fr %.2f BSF %.1f 2BSF %.1f FTF %.2f BPFO %.1f BPFI %.1f'%(fr,o['bsf']*fr,2*o['bsf']*fr,o['ftf']*fr,o['bpfo']*fr,o['bpfi']*fr))
    for lo,hi in BANDS[:3]:
        e=np.abs(np.convolve(X[i],bandpass(lo,hi),'valid'))
        e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
        f=np.fft.rfftfreq(len(e),1/FS)
        m=(f>5)&(f<600); Em=E[m]; fm=f[m]
        z=(Em-Em.mean())/Em.std()
        top=np.argsort(-z)[:8]
        print(' band',lo,hi,' '.join('%.0fHz(%.0fx,z%.1f)'%(fm[t],0,z[t]) for t in top).replace('(0x,','('), ' | orders', ' '.join('%.2f'%(fm[t]/fr) for t in top))
