import numpy as np
from scipy.signal import hilbert
d=np.load('cases.npz'); X=d['X']
fs=3200;N=3200;nfft=1<<15
w=np.kaiser(N+1,9.49)[:-1]
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean()
    # bandpass around f via FFT mask 30-90 Hz
    F=np.fft.rfft(x); f=np.fft.rfftfreq(N,1/fs); F[(f<30)|(f>90)]=0
    z=hilbert(np.fft.irfft(F,N)); a=np.abs(z); a=a/a.mean()-1
    ph=np.unwrap(np.angle(z)); inst=np.diff(ph)*fs/2/np.pi
    m=np.abs(np.fft.rfft(a*w,nfft)); fe=np.arange(len(m))*fs/nfft
    m=20*np.log10(m/ (w.sum())+1e-12)
    out=[]
    for fq in np.arange(1,16,1.0):
        j=(fe>=fq-0.5)&(fe<fq+0.5); out.append(m[j].max())
    print(i, ' '.join(f'{v:6.1f}' for v in out), ' instf mean %.3f std %.3f'%(inst[200:-200].mean(),inst[200:-200].std()))
