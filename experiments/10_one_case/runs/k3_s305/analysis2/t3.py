import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import HandNet, fault_orders, FS, WIN
from iter2 import Net
import iter1
d=np.load('cases.npz'); X=d['X']
C=['N','IR','B','OR']
rng=np.random.default_rng(1); o=fault_orders()
def train(rate,amp,jit,modf=None):
    s=np.zeros(WIN); T=1/rate; tt=rng.uniform(0,T)
    while tt<WIN/FS:
        n0=int(tt*FS); L=min(400,WIN-n0); a=amp*(1 if modf is None else max(0,np.cos(2*np.pi*modf*tt)))
        s[n0:n0+L]+=a*np.exp(-np.arange(L)/60)*np.sin(2*np.pi*3500*np.arange(L)/FS)
        tt+=T*(1+jit*rng.standard_normal())
    return s
base=X[3].astype(float); sd=base.std(); rpm=1730; fr=rpm/60
for name,key,mod in [('IR','bpfi',fr),('OR','bpfo',None),('B','bsf',o['ftf']*fr)]:
  mult=2 if key=='bsf' else 1
  for jit in [0.01,0.05]:
    for amp in [6,10,20]:
        xx=base+train(mult*o[key]*fr*(0.96 if key=='bsf' else 1),amp*sd,jit,mod)
        xt=torch.tensor(xx[None,None],dtype=torch.float32)
        out,s=Net(rpm)(xt,True); p1=iter1.Net(rpm)(xt).argmax().item(); p0=HandNet(rpm)(xt).argmax().item()
        print(name,jit,amp,'v1',C[p0],'it1',C[p1],'it2',C[out.argmax().item()],'g',round(s['g'].item(),2),'L',np.round(s['L'][0].numpy(),1),'sc',np.round(s['sc'][0].numpy(),1))
