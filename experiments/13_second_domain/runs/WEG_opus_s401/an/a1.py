import numpy as np
d=np.load('cases.npz'); X=d['X']
fs=3200
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs
    nf=1<<18; w=np.kaiser(N,9.49)
    S=np.abs(np.fft.rfft(x*w,nf)); f=np.arange(len(S))*fs/nf
    k0=np.argmax(S*(f>10)*(f<75)); f0=f[k0]
    db=20*np.log10(S/S[k0]+1e-15)
    # harmonics
    hs=[]
    for h in range(2,12):
        kk=np.argmin(abs(f-h*f0)); m=slice(kk-40,kk+41); hs.append(round(db[m].max(),1))
    print(i,d['y'][i],d['load'][i],'f0=%.3f'%f0,'harm',hs)
    # strongest peaks 75-1600 Hz excluding harmonics
    from scipy.signal import find_peaks
    pk,_=find_peaks(db,distance=int(1.0*nf/fs))
    pk=[p for p in pk if f[p]>3 and db[p]>-50 and min(abs(f[p]-h*f0) for h in range(0,30))>4]
    pk=sorted(pk,key=lambda p:-db[p])[:20]
    print('  ',' '.join(f'{f[p]:.1f}({db[p]:.0f})' for p in sorted(pk)))
