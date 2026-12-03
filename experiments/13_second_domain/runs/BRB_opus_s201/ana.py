import numpy as np, sys
d=np.load('cases.npz'); X=d['X'].astype(float); y=d['y']
fs=3200; N=X.shape[2]; nfft=1<<20
w=np.kaiser(N,9.49)
fmin=float(sys.argv[1]); fmax=float(sys.argv[2]); thr=float(sys.argv[3])
for i in range(6):
    a=X[i,0]-X[i,0].mean()
    S=np.abs(np.fft.rfft(a*w,nfft)); f=np.arange(len(S))*fs/nfft
    k0=np.argmax(S[(f>10)&(f<75)])+np.searchsorted(f,10); A1=S[k0]; f1=f[k0]
    db=20*np.log10(S/A1+1e-15)
    m=(f>fmin)&(f<fmax)
    idx=np.where(m)[0]
    pk=[k for k in idx if db[k]>db[k-1] and db[k]>=db[k+1] and db[k]>thr]
    print(i,y[i],'f1=%.3f'%f1, ' '.join('%.2f(%.0f)'%(f[k],db[k]) for k in pk))
