import numpy as np, t2w_base as tb
from scipy.signal import butter, sosfiltfilt, hilbert, welch
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); y=d['y']; rpm=d['rpm']
print(y,rpm)
o=tb.fault_orders(); print(o)
for i in range(6):
    x=X[i]; f,P=welch(x,48000,nperseg=4096)
    bands=[(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,24000)]
    print(i, 'rms %.3g kurt %.2f'%(x.std(), ((x-x.mean())**4).mean()/x.var()**2), ' '.join('%.2e'%P[(f>=a)&(f<b)].sum() for a,b in bands))
