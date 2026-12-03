import numpy as np
d=np.load('cases.npz'); X=d['X']
fs=3200
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs
    w=np.kaiser(N,9.49)
    fg=np.arange(55,65,0.0005)
    S=np.abs(np.exp(-2j*np.pi*np.outer(fg,t))@(x*w)); f0=fg[np.argmax(S)]
    c=np.sum(x*w*np.exp(-2j*np.pi*f0*t))/w.sum()*2
    r=x-np.real(c*np.exp(2j*np.pi*f0*t)); A=abs(c)
    wh=np.hanning(N)
    D=np.arange(1.0,12.01,0.25)
    L=np.abs(np.exp(-2j*np.pi*np.outer(f0-D,t))@(r*wh))/wh.sum()*2
    U=np.abs(np.exp(-2j*np.pi*np.outer(f0+D,t))@(r*wh))/wh.sum()*2
    Ld=20*np.log10(L/A);Ud=20*np.log10(U/A)
    print(i,d['y'][i],d['load'][i])
    print(' D ',' '.join(f'{v:4.1f}' for v in D[::2]))
    print(' L ',' '.join(f'{v:4.0f}' for v in Ld[::2]))
    print(' U ',' '.join(f'{v:4.0f}' for v in Ud[::2]))
