import numpy as np, sys
fs=3200
rng=np.random.default_rng(0)
def stat(x,Dhi=7.56,FLO=(2,30)):
    N=len(x); t=np.arange(N)/fs; T=N/fs
    w=np.kaiser(N,9.49)
    k=np.fft.rfft(x*w,1<<17); ff=np.arange(len(k))*fs/(1<<17)
    f0=ff[np.argmax(abs(k)*(ff>10)*(ff<75))]
    c=np.sum(x*w*np.exp(-2j*np.pi*f0*t))/w.sum()*2
    r=x-np.real(c*np.exp(2j*np.pi*f0*t)); A=abs(c)
    wh=np.hanning(N); nf=1<<int(np.ceil(np.log2(8*N)))
    R=np.abs(np.fft.rfft(r*wh,nf))/wh.sum()*2; f=np.arange(len(R))*fs/nf
    db=20*np.log10(R/A+1e-15)
    m=(abs(f-f0)>=FLO[0]/T*T)&(abs(f-f0)<=FLO[1]); fl=np.median(db[m])
    D=np.arange(2.0/T,Dhi,1/(8*T))
    def rd(fr,tol): return np.array([db[(f>=a-tol)&(f<=a+tol)].max() for a in fr])
    L=rd(f0-D,0.25/T); U=rd(f0+D,1.0/T)
    return ((L+U)/2).max()-fl
for N in [3200,12800]:
    t=np.arange(N)/fs
    v=[stat(np.cos(2*np.pi*60*t+1)+10**(-45/20)*rng.standard_normal(N)*np.sqrt(N)/40) for _ in range(300)]
    print(N,np.percentile(v,[50,90,95,99]).round(2))
