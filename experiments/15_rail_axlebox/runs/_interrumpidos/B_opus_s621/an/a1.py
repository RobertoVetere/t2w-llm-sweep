import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; fr=500/60
o=dict(bpfo=6.1851,bpfi=8.8149,bsf=2.7008,ftf=0.4123)
# PSD in bands
f,P=ss.welch(X,fs,nperseg=4096)
edges=[0,500,1000,2000,3000,4000,6000,8000,10000,13000,16000,20000,24000]
for i in range(6):
    print(i,' '.join('%.1e'%P[i,(f>=a)&(f<b)].sum() for a,b in zip(edges[:-1],edges[1:])))
# spectral kurtosis per band via STFT
for i in range(6):
    F,T,Z=ss.stft(X[i],fs,nperseg=256)
    A=np.abs(Z)**2
    sk=(A**2).mean(1)/(A.mean(1)**2)-2
    top=np.argsort(sk)[-5:][::-1]
    print(i,'SK top',[(int(F[j]),round(sk[j],1)) for j in top])
