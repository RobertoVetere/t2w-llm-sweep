import numpy as np
d=np.load('cases.npz'); X=d['X']
fs=3200
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs; T=N/fs
    w=np.kaiser(N,9.49)
    fg=np.arange(55,65,0.0005)
    S=np.abs(np.exp(-2j*np.pi*np.outer(fg,t))@(x*w)); f0=fg[np.argmax(S)]
    c=np.sum(x*w*np.exp(-2j*np.pi*f0*t))/w.sum()*2
    r=x-np.real(c*np.exp(2j*np.pi*f0*t)); A=abs(c)
    wh=np.hanning(N)
    nf=1<<15; R=np.abs(np.fft.rfft(r*wh,nf))/wh.sum()*2; f=np.arange(len(R))*fs/nf
    db=20*np.log10(R/A+1e-15)
    def med(lo,hi):
        m=(abs(f-f0)>=lo)&(abs(f-f0)<=hi); return np.median(db[m])
    D=np.arange(2.0,7.56,0.125)
    def rd(fr,tol): 
        return np.array([db[(f>=a-tol)&(f<=a+tol)].max() for a in fr])
    L=rd(f0-D,0.25/T); U=rd(f0+D,1.0/T)
    pair=(L+U)/2; mn=np.minimum(L,U+12)
    print(i,d['y'][i],'F2[2,30]=%.1f F3[2,f0]=%.1f F4[10,f0]=%.1f  pairmax=%.1f@%.2f  minmax=%.1f@%.2f'%(med(2,30),med(2,f0),med(10,f0),pair.max(),D[pair.argmax()],mn.max(),D[mn.argmax()]))
