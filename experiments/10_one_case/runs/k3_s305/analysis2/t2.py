import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import HandNet, fault_orders, FS, WIN
from iter2 import Net
import iter1
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
C=['N','IR','B','OR']
for i in range(8):
    n=Net(float(R[i])); out,s=n(torch.tensor(X[i][None,None]),True)
    print(i,C[y[i]],C[out.argmax().item()],np.round(out[0].numpy(),2),'L',np.round(s['L'][0].numpy(),2),'g',round(s['g'].item(),2))
# synthetic race faults: decaying 3.5kHz resonance impacts at BPFI/BPFO + healthy noise from case 3
rng=np.random.default_rng(0); o=fault_orders(); t=np.arange(WIN)/FS
def train(rate,amp,rpm,jit=0.0):
    s=np.zeros(WIN); T=1/rate; k=0; tt=rng.uniform(0,T)
    while tt<WIN/FS:
        n0=int(tt*FS); L=min(400,WIN-n0); s[n0:n0+L]+=amp*np.exp(-np.arange(L)/60)*np.sin(2*np.pi*3500*np.arange(L)/FS)
        tt+=T*(1+jit*rng.standard_normal())
    return s
base=X[3].astype(float); sd=base.std()
for name,key in [('IR','bpfi'),('OR','bpfo')]:
  for jit in [0,0.02]:
    for amp in [0.5,1,2,4,8]:
        rpm=1730; xx=base+train(o[key]*rpm/60,amp*sd,rpm,jit)
        xt=torch.tensor(xx[None,None],dtype=torch.float32)
        p2=Net(rpm)(xt).argmax().item(); p1=iter1.Net(rpm)(xt).argmax().item(); p0=HandNet(rpm)(xt).argmax().item()
        print(name,jit,amp,'v1',C[p0],'iter1',C[p1],'iter2',C[p2])
