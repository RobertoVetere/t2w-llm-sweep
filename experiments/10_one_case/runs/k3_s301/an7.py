import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(8):
    f,P=welch(X[i],FS,nperseg=2048)
    out=[]
    for lo,hi in BANDS[:3]:
        m=(f>=lo)&(f<hi); p=P[m]
        beff=p.sum()**2/(p**2).sum()*(f[1]-f[0])
        out.append('Beff %4.0f pk %5.0f'%(beff,f[m][p.argmax()]))
    # octave-ish profile
    prof=[10*np.log10(P[(f>=a)&(f<b)].sum()*(f[1]-f[0])) for a,b in [(0,500),(500,1000),(1000,2000),(2000,3000),(3000,4500),(4500,6000),(6000,10000),(10000,24000)]]
    print(i,y[i],' | '.join(out),' dB:',' '.join('%5.1f'%v for v in prof))
