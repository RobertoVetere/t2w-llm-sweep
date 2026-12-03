import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net({'P':1,'rated_slip':0.042}); F=n.features(X)
# recompute u then spectrum with rectangular window and raw (no boxcar) check
FS=3200
for i in range(6):
    f=float(F['f0'][i]); x=X[i,0].double().numpy(); x=x-x.mean(); t=np.arange(len(x))/FS
    m=torch.tensor(x*np.exp(-2j*np.pi*f*t))
    for _ in range(2): m=n._boxcar_period(m,FS/f)
    m=m.numpy(); a=np.log(abs(m)); a-=a.mean(); dp=np.angle(m[1:]*np.conj(m[:-1])); dp-=dp.mean()
    ph=np.r_[0,np.cumsum(dp)]; ph-=ph.mean(); u=a+1j*ph
    M=len(u); nf=1<<16; U=np.abs(np.fft.fft(u,nf))/M; fr=np.fft.fftfreq(nf,1/FS)
    offs=np.arange(0.5,8.01,0.25)
    g=lambda o: 20*np.log10(U[int(round(o/(FS/nf)))%nf])
    print('case',i,d['y'][i],d['load'][i])
    print(' L',' '.join('%4.0f'%g(-o) for o in offs))
    print(' U',' '.join('%4.0f'%g(o) for o in offs))
    # AM and PM separately
    A=np.abs(np.fft.fft(a,nf))/M; Pp=np.abs(np.fft.fft(ph,nf))/M
    print(' AM',' '.join('%4.0f'%(20*np.log10(A[int(round(o/(FS/nf)))])) for o in offs))
    print(' PM',' '.join('%4.0f'%(20*np.log10(Pp[int(round(o/(FS/nf)))])) for o in offs))
print('offs',' '.join('%4.2f'%o for o in np.arange(0.5,8.01,0.25)))
