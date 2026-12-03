import numpy as np
from scipy.signal import find_peaks
d=np.load('cases.npz'); X=d['X']
fs=3200;N=3200;nfft=1<<16
w=np.kaiser(N+1,9.49)[:-1]
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,nfft)); f=np.arange(len(m))*fs/nfft
    db=20*np.log10(m/m.max())
    p,_=find_peaks(db,distance=int(3*nfft/fs))
    p=p[f[p]>130]; p=p[np.argsort(db[p])[::-1][:14]]
    print(i, ' '.join(f'{f[k]:.1f}({db[k]:.0f})' for k in sorted(p)))
