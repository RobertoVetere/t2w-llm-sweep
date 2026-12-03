import numpy as np
d=np.load('cases.npz'); X=d['X']; fs=3200
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs
    w=np.kaiser(N,9.49)
    fg=np.arange(59,61,0.0005)
    S=np.abs(np.exp(-2j*np.pi*np.outer(fg,t))@(x*w)); f0=fg[np.argmax(S)]
    c=np.sum(x*w*np.exp(-2j*np.pi*f0*t))/w.sum()*2
    r=x-np.real(c*np.exp(2j*np.pi*f0*t)); A=abs(c)
    wh=np.hanning(N); nf=1<<15
    R=np.abs(np.fft.rfft(r*wh,nf))/wh.sum()*2; f=np.arange(len(R))*fs/nf
    db=20*np.log10(R/A+1e-15)
    print('case',i,'y',d['y'][i],'load',d['load'][i],'f0=%.3f'%f0)
    for h in [1,3,5,7]:
        m=(f>h*f0-12)&(f<h*f0+12)
        ff=f[m]; dd=db[m]
        # local peaks
        pk=[j for j in range(1,len(dd)-1) if dd[j]>=dd[j-1] and dd[j]>=dd[j+1] and dd[j]>-60]
        pk=sorted(pk,key=lambda j:-dd[j])[:8]
        print('  h%d:'%h,' '.join('%+.2f:%.1f'%(ff[j]-h*f0,dd[j]) for j in sorted(pk)))
