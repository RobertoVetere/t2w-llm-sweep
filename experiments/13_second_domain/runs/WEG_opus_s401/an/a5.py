import numpy as np
d=np.load('cases.npz'); X=d['X']
fs=3200
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs
    w=np.kaiser(N,9.49)
    nf=1<<17; S=np.abs(np.fft.rfft(x*w,nf))/w.sum()*2; f=np.arange(len(S))*fs/nf
    kk=np.argmax(S*(f>10)*(f<75)); A=S[kk]; f0=f[kk]
    db=20*np.log10(S/A)
    print(i,d['y'][i])
    for h in [1,2,3,5,7]:
        D=np.arange(-12,12.01,1.0)
        v=[db[np.argmin(abs(f-(h*f0+dd)))] for dd in D]
        print('  h%d'%h,' '.join(f'{a:4.0f}' for a in v))
