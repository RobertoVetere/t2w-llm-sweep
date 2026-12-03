import numpy as np
d=np.load('/tmp/wsp13/WEG_opus_s402/cases.npz'); X=d['X']
fs=3200;N=3200;nfft=1<<16
w=np.kaiser(N+1,9.49)[:-1]
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,nfft)); f=np.arange(len(m))*fs/nfft
    db=20*np.log10(m/m.max()+1e-15)
    # local maxima above 190 Hz, not near harmonics of 60
    from scipy.signal import find_peaks
    p,_=find_peaks(db,distance=int(2*nfft/fs))
    p=[k for k in p if f[k]>190]
    p=sorted(p,key=lambda k:-db[k])[:14]
    print(i,d['load'][i],' '.join(f'{f[k]:.2f}({db[k]:.0f})' for k in sorted(p)))
