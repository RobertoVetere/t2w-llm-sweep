import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm, X.std(axis=-1).ravel())
net=tb.HandNet(500)
for i in range(6):
    ch=torch.tensor(X[i,:,:]).reshape(8,1,24000)
    out,sc=net(ch,return_scores=True)
    print(i, sc.numpy().round(2).tolist())
# PSD per band
from numpy.fft import rfft
for i in range(6):
    s=X[i,0]; S=np.abs(rfft(s*np.hanning(len(s))))**2
    f=np.fft.rfftfreq(len(s),1/48000)
    bands=[(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,24000)]
    print(i,[f"{10*np.log10(S[(f>=a)&(f<b)].sum()):.1f}" for a,b in bands])
