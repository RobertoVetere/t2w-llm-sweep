import numpy as np
d=np.load('cases.npz'); X=d['X']; fs=3200
def spec(x):
    x=x-x.mean(); N=len(x); t=np.arange(N)/fs
    w=np.kaiser(N,9.49); fg=np.arange(59,61,0.0005)
    S=np.abs(np.exp(-2j*np.pi*np.outer(fg,t))@(x*w)); f0=fg[np.argmax(S)]
    c=np.sum(x*w*np.exp(-2j*np.pi*f0*t))/w.sum()*2
    r=x-np.real(c*np.exp(2j*np.pi*f0*t)); A=abs(c)
    wh=np.hanning(N); nf=1<<15
    R=np.abs(np.fft.rfft(r*wh,nf))/wh.sum()*2; f=np.arange(len(R))*fs/nf
    return f0,f,20*np.log10(R/A+1e-15)
for i in range(6):
    f0,f,db=spec(X[i,0].astype(float))
    def rd(a,tol): return db[(f>=a-tol)&(f<=a+tol)].max()
    band=(abs(f-f0)>=2.5)&(abs(f-f0)<=min(4*7.56,30)); fl=np.median(db[band])
    D=np.arange(2.5,7.56,0.0625)
    res=[]
    for dd in D:
        l1=rd(f0-dd,0.25);u1=rd(f0+dd,1);l2=rd(f0-2*dd,1);u2=rd(f0+2*dd,1)
        res.append((0.5*(l1+u1),0.25*(l1+u1+l2+u2),l1,u1,l2,u2))
    res=np.array(res)
    j2=res[:,0].argmax(); j4=res[:,1].argmax()
    print(i,d['y'][i],'fl=%.1f  pair2 %.1f(+%.1f)@%.2f  quad %.1f(+%.1f)@%.2f lines'%(fl,res[j2,0],res[j2,0]-fl,D[j2],res[j4,1],res[j4,1]-fl,D[j4]),np.round(res[j4,2:],1))
