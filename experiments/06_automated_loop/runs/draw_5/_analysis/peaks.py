import numpy as np, sys
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load(sys.argv[1]); X,y,rpm=d['X'],d['y'],d['rpm']
FS=48000
bands=[(1000,3000),(3000,6000),(6000,10000),(2000,4000),(500,1500)]
for i in [int(a) for a in sys.argv[2:]]:
    fr=rpm[i]/60; x=X[i]-X[i].mean()
    print(f'=== case {i} y={y[i]} rpm={rpm[i]} rms={x.std():.3f} kurt={((x-x.mean())**4).mean()/x.var()**2:.2f}')
    for lo,hi in bands:
        sos=butter(4,[lo,hi],'bandpass',fs=FS,output='sos'); v=sosfiltfilt(sos,x)
        e=np.abs(hilbert(v))**2; e-=e.mean()
        N=len(e)*8; S=np.abs(np.fft.rfft(e*np.hanning(len(e)),N)); f=np.fft.rfftfreq(N,1/FS)
        m=(f>3)&(f<600); S=S[m]; f=f[m]; z=(S-np.median(S))/(1.4826*np.median(np.abs(S-np.median(S))))
        # local maxima top 8
        lm=np.where((z[1:-1]>z[:-2])&(z[1:-1]>z[2:]))[0]+1
        top=lm[np.argsort(-z[lm])][:8]
        kv=((v)**4).mean()/v.var()**2
        print(f' {lo}-{hi} rms={v.std():.3f} k={kv:.1f}: '+' '.join(f'{f[t]/fr:.2f}x({z[t]:.0f})' for t in top))
