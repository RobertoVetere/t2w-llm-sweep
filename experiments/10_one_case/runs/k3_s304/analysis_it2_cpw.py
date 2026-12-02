import numpy as np, torch
from t2w_base import HandNet
def kex_bands(x, cpw):
    x=torch.tensor(x[:,None,:],dtype=torch.float32)
    if cpw:
        Xf=torch.fft.rfft(x); x=torch.fft.irfft(Xf/(Xf.abs()+1e-12*Xf.abs().max()),n=x.shape[-1])
    b=HandNet(1750.)
    with torch.no_grad():
        yb=b.fb(x)[:,0::2]
    return ((yb**4).mean(-1)/(yb**2).mean(-1)**2-3).numpy()
d=np.load('cases.npz'); X,y=d['X'],d['y']
for cpw in [0,1]:
    print('CPW',cpw); k=kex_bands(X,cpw)
    for i in range(8): print(i,y[i],np.round(k[i],2))
rng=np.random.default_rng(1)
W=rng.standard_normal((100,24000)).astype(np.float32)
k=kex_bands(W,1); print('white CPW max over bands: mean',k.max(1).mean().round(3),'max',k.max().round(3))
