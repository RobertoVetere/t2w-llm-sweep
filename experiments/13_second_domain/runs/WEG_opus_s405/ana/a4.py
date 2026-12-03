import numpy as np,sys
exec(open('ana/a2.py').read().split('for i in range(6)')[0])
for i in range(6):
    x=X[i,0]-X[i,0].mean(); f0=float(F['f0'][i])
    z=demod(x,f0)
    a=np.log(np.abs(z)); a-=a.mean()
    dphi=np.angle(z[1:]*np.conj(z[:-1])); dphi-=dphi.mean()
    ph=np.concatenate([[0],np.cumsum(dphi)]); ph-=ph.mean()
    u=a+1j*ph
    M=len(u); w=np.hanning(M); nf=16384; bh=FS/nf
    U=np.fft.fft(u*w,nf)/w.sum(); db=20*np.log10(np.abs(U)+1e-15)
    fr=np.fft.fftfreq(nf,1/FS)
    T=M/FS
    for lo,hi in [(2,30),(2,f0/2),(5,f0/2)]:
        m=(np.abs(fr)>=lo)&(np.abs(fr)<=hi)
        print(i,y[i],lo,'%.0f'%hi,'median %.1f'%np.median(db[m]), 'p90 %.1f'%np.percentile(db[m],90),end=' | ')
    print('T',T)
