"""Analysis helpers (not part of the network). Synthetic signals only + network internals."""
import numpy as np, torch, torch.nn as nn
from t2w_base import HandNet, fault_orders, FS, WIN, NPH
rng=np.random.default_rng(0)
def parts(rpm, X):
    b=HandNet(float(rpm)); x=torch.tensor(np.asarray(X)[:,None,:],dtype=torch.float32)
    with torch.no_grad():
        yf=b.fb(x); e=b.pool(b.absum(torch.relu(yf))); z=torch.relu(b.fourier(e)); Bn,K,_=z.shape
        m=nn.functional.max_pool1d(z.view(Bn*K,1,-1),NPH,NPH).view(Bn,K,b.F); zs=b.norm(m)
        g=b.slotmax(b.gather(zs).view(Bn*K,1,-1)).view(Bn,K,b.nh); sc=b.harm(g).max(1).values
        yb=yf[:,0::2]; k=(yb**4).mean(-1)/(yb**2).mean(-1)**2-3
    return sc.numpy(), k.numpy()
def train(rpm, rate, mod=None, jit=0.0, res=3000., snr=1.0, keep=1.0):
    """impact train: decaying resonance at `res`, period 1/rate with jitter, optional AM at `mod`."""
    x=np.zeros(WIN); T=1/rate; tk=rng.uniform(0,T)
    while tk<WIN/FS:
        a=(1 if mod is None else (1+0.8*np.cos(2*np.pi*mod*tk)))
        if rng.uniform()<keep:
            i=int(tk*FS); L=min(600,WIN-i); tt=np.arange(L)/FS
            x[i:i+L]+=a*np.exp(-tt*800)*np.sin(2*np.pi*res*tt)
        tk+=T*(1+jit*rng.standard_normal())
    return x+snr*rng.standard_normal(WIN)*x.std()
def synth(kind, rpm, n, **kw):
    o=fault_orders(); fr=rpm/60
    rate,mod={'OR':(o['bpfo']*fr,None),'IR':(o['bpfi']*fr,fr)}[kind]
    return np.stack([train(rpm,rate,mod,res=rng.uniform(1500,5000),**kw) for _ in range(n)]).astype(np.float32)
