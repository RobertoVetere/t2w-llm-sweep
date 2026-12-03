import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm, X.shape, X.std(axis=2).ravel())
for i in range(6):
    net=tb.HandNet(float(rpm[i]))
    ch=torch.tensor(X[i,0,:192000].reshape(8,1,24000))
    out,sc=net(ch,return_scores=True)
    print(i, np.round(sc.numpy(),2).tolist())
# PSD per band
from scipy.signal import welch
for i in range(6):
    f,p=welch(X[i,0],48000,nperseg=4096)
    bands=[(0,500),(500,1000),(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,24000)]
    print(i,[f"{10*np.log10(p[(f>=a)&(f<b)].sum()):.1f}" for a,b in bands])
