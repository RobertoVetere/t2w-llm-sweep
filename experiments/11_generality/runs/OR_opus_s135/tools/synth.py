import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s135')
import numpy as np, torch
from iter1 import Net
from t2w_base import fault_orders, FS, WIN
o=fault_orders(); rng=np.random.default_rng(0); t=np.arange(WIN)/FS
def train(f, mod=None):
    x=np.zeros(WIN); tk=np.arange(0,0.5,1/f)
    for tt in tk:
        i=int(tt*FS); a=1.0 if mod is None else 0.5*(1+np.cos(2*np.pi*mod*tt))
        n=np.arange(WIN-i); x[i:]+=a*np.exp(-n/FS*800)*np.sin(2*np.pi*4000*n/FS)
    return x+0.3*rng.standard_normal(WIN)
for rpm in [1730,1750,1772,1797]:
    fr=rpm/60
    for name,sig in [('IR',train(o['bpfi']*fr,fr)),('B',train(2*o['bsf']*fr,o['ftf']*fr)),('OR',train(o['bpfo']*fr)),('N',0.3*rng.standard_normal(WIN))]:
        out=Net(rpm)(torch.tensor(sig,dtype=torch.float32).view(1,1,-1))[0].numpy()
        print(rpm,name,np.round(out,2),['N','IR','B','OR'][out.argmax()])
