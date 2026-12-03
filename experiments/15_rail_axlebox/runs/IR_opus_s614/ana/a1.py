import numpy as np
from scipy import signal
d=np.load('cases.npz');X=d['X'][:,0].astype(float)
fs=48000
for i in range(6):
    x=X[i]
    f,P=signal.welch(x,fs,nperseg=4096)
    # band energies by octave-ish bands
    edges=[0,500,1000,2000,3000,4000,6000,8000,10000,12000,16000,20000,24000]
    s=[P[(f>=edges[k])&(f<edges[k+1])].sum() for k in range(len(edges)-1)]
    print(i,' '.join('%.1e'%v for v in s))
    ks=[]
    for k in range(len(edges)-1):
        lo,hi=max(edges[k],50),min(edges[k+1],23900)
        b,a=signal.butter(4,[lo,hi],'bandpass',fs=fs)
        y=signal.filtfilt(b,a,x); ks.append(((y**4).mean()/(y**2).mean()**2))
    print('  kurt',' '.join('%.1f'%v for v in ks))
