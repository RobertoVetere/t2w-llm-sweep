import numpy as np
d=np.load('cases.npz'); X=d['X']
fs=3200
def dtft(x,w,f,t): return np.sum(x*w*np.exp(-2j*np.pi*f*t))
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean(); N=len(x); t=np.arange(N)/fs
    w=np.kaiser(N,9.49)
    fg=np.arange(55,65,0.0005)
    E=np.exp(-2j*np.pi*np.outer(fg,t))
    S=np.abs(E@(x*w)); f0=fg[np.argmax(S)]
    c=dtft(x,w,f0,t)/w.sum()*2  # complex amplitude
    r=x-np.real(c*np.exp(2j*np.pi*f0*t))
    A=abs(c)
    wh=np.hanning(N)
    fr=np.arange(40,80,0.125)
    R=np.abs(np.exp(-2j*np.pi*np.outer(fr,t))@(r*wh))/wh.sum()*2
    db=20*np.log10(R/A)
    # broadband floor: 200-1500 Hz rms per bin with same window
    fb=np.arange(200,1500,0.5); B=np.abs(np.exp(-2j*np.pi*np.outer(fb,t))@(x*wh))/wh.sum()*2
    fl=20*np.log10(np.median(B)/A)
    print(i,d['y'][i],d['load'][i],'f0=%.4f floorMed=%.1f'%(f0,fl), 'resid@f0', round(20*np.log10(R[np.argmin(abs(fr-f0))]/A),1))
    print(' ',' '.join(f'{a:.1f}:{b:.0f}' for a,b in zip(fr[::4],db[::4])))
