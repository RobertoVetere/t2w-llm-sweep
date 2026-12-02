import numpy as np, torch
from iter2 import Net
from iter1 import Net as Net1
from t2w_base import HandNet, fault_orders
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        o=Net(float(rpm[i]))(x)[0]; o1=Net1(float(rpm[i]))(x)[0]; o0=HandNet(float(rpm[i]))(x)[0]
    print(i,y[i],o.argmax().item(),np.round(o.numpy(),2),' iter1',np.round(o1.numpy(),2),' B/OR==v1',torch.equal(o[2:],o0[2:]))
print(Net(1750).ir_names, Net(1730).w_tot)
fo=fault_orders(); fs=48000; rng=np.random.default_rng(0)
def train(f_ord, rpm, mod=None, fc=3500):
    fr=rpm/60; s=np.zeros(24000)
    for t0 in np.arange(0,0.5,1/(f_ord*fr)):
        k=int(t0*fs); n=np.arange(24000-k); a=1.0 if mod is None else 0.5*(1+np.cos(2*np.pi*mod*fr*t0))
        s[k:]+=a*np.exp(-n/fs*800)*np.sin(2*np.pi*fc*n/fs)
    return s+0.3*rng.standard_normal(24000)
for r in (1730,1750,1772,1797):
  for name,s in [('OR',train(fo['bpfo'],r)),('B',train(2*fo['bsf'],r,mod=fo['ftf'])),('IR',train(fo['bpfi'],r,mod=1.0)),('noise',0.3*rng.standard_normal(24000))]:
    x=torch.tensor(s[None,None],dtype=torch.float32)
    with torch.no_grad(): print(r,name,np.round(Net(r)(x)[0].numpy(),2),' iter1',np.round(Net1(r)(x)[0].numpy(),2))
