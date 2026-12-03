import numpy as np,sys
exec(open('ana/a2.py').read().split('for i in range(6)')[0])
for i in range(6):
    x=X[i,0]-X[i,0].mean(); f0=float(F['f0'][i])
    z=demod(x,f0)
    a=np.log(np.abs(z)); a-=a.mean()
    dphi=np.angle(z[1:]*np.conj(z[:-1])); dphi-=dphi.mean()
    ph=np.concatenate([[0],np.cumsum(dphi)]); ph-=ph.mean()
    u=a+1j*ph
    M=len(u); w=np.hanning(M); nf=16384; bh=FS/nf; T=M/FS
    U=np.fft.fft(u*w,nf)/w.sum(); A=np.abs(U)
    lo=2.5/T; hi=2*1.5*0.042*f0
    ks=np.arange(int(np.ceil(lo/bh)),int(hi/bh)+1)
    L=A[-ks]; Uu=A[ks]
    D=np.clip(L-Uu,1e-9,None); Ddb=20*np.log10(D)
    j=np.argmax(Ddb)
    fr=np.fft.fftfreq(nf,1/FS); m=(np.abs(fr)>=lo)&(np.abs(fr)<=f0/2)
    fl=np.median(20*np.log10(A[m]))
    print(i,y[i],'D max %.1f at %.2f Hz  L %.1f U %.1f  Lmax %.1f floor %.1f'%(Ddb[j],ks[j]*bh,20*np.log10(L[j]),20*np.log10(Uu[j]),20*np.log10(L.max()),fl))
