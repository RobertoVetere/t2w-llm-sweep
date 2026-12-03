import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'].astype(np.float64);y=d['y']
FS=3200.
n=tb.Net({'P':1,'rated_slip':0.042})
F=n.features(torch.tensor(X))
def demod(x,f0):
    N=len(x); t=np.arange(N)/FS
    m=x*np.exp(-2j*np.pi*f0*t)
    L=FS/f0
    S=np.concatenate([[0],np.cumsum(m)])
    def Sat(p):
        i=np.floor(p).astype(int); fr=p-i
        return S[i]*(1-fr)+S[np.minimum(i+1,N)]*fr
    for _ in range(2):
        Np=len(m); S=np.concatenate([[0],np.cumsum(m)]); N=Np
        pos=np.arange(0,Np-L-1)
        m=(Sat(pos+L)-Sat(pos))/L
    return m
for i in range(6):
    x=X[i,0]-X[i,0].mean(); f0=float(F['f0'][i])
    z=demod(x,f0)
    a=np.log(np.abs(z)); a-=a.mean()
    dphi=np.angle(z[1:]*np.conj(z[:-1])); dphi-=dphi.mean()
    ph=np.concatenate([[0],np.cumsum(dphi)]); ph-=ph.mean()
    u=a+1j*ph
    M=len(u); w=np.kaiser(M,6); nf=8192
    U=np.fft.fft(u*w,nf)/w.sum()   # amplitude of a line e^{jwt} with amp c -> c
    fr=np.fft.fftfreq(nf,1/FS)
    db=20*np.log10(np.abs(U)+1e-15)
    print('case',i,'y',y[i],'load',d['load'][i],'f0 %.3f'%f0, 'AMrms %.4f PMrms %.4f'%(a.std(),ph.std()))
    for sgn in (-1,1):
        offs=np.arange(0,12.01,0.5)
        print(('  -' if sgn<0 else '  +'),' '.join('%5.1f'%db[int(round(sgn*o/(FS/nf)))%nf] for o in offs))
