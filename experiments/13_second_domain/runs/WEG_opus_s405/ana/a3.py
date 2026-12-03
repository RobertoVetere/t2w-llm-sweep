import numpy as np,sys
exec(open('ana/a2.py').read().split('for i in range(6)')[0])
win=sys.argv[1]
for i in range(6):
    x=X[i,0]-X[i,0].mean(); f0=float(F['f0'][i])
    z=demod(x,f0)
    a=np.log(np.abs(z)); a-=a.mean()
    dphi=np.angle(z[1:]*np.conj(z[:-1])); dphi-=dphi.mean()
    ph=np.concatenate([[0],np.cumsum(dphi)]); ph-=ph.mean()
    u=a+1j*ph
    M=len(u); w=np.hanning(M) if win=='hann' else (np.ones(M) if win=='rect' else np.kaiser(M,float(win))); nf=16384
    U=np.fft.fft(u*w,nf)/w.sum()
    db=20*np.log10(np.abs(U)+1e-15)
    print('case',i,'y',y[i],'load',d['load'][i])
    offs=np.arange(0.5,9.01,0.5)
    for sgn in (-1,1):
        print(('  -' if sgn<0 else '  +'),' '.join('%5.1f'%db[int(round(sgn*o/(FS/nf)))%nf] for o in offs))
