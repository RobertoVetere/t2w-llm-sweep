import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet, fault_orders, FS, WIN
o=fault_orders(); rng=np.random.default_rng(3)
def synth(kind, rpm, amp, jit=0.01):
    fr=rpm/60; t=np.arange(WIN)/FS
    x=rng.standard_normal(WIN)*0.07+0.05*np.sin(2*np.pi*3500*t)*(1+0.5*np.cos(2*np.pi*4*fr*t))
    if kind=='N': return x
    f=o['bpfo' if kind=='OR' else 'bpfi' if kind=='IR' else 'bsf']*fr*(2 if kind=='B' else 1)
    tt=np.arange(int(0.05*FS))/FS; ring=np.exp(-800*tt)*np.sin(2*np.pi*3300*tt)
    tk=0.0; s=np.zeros(WIN)
    while tk<WIN/FS:
        i=int(tk*FS); a=amp
        if kind=='IR': a*=1+np.cos(2*np.pi*fr*tk)
        if kind=='B': a*=(1+np.cos(2*np.pi*o['ftf']*fr*tk))*rng.uniform(0,1)
        n=min(len(ring),WIN-i); s[i:i+n]+=a*ring[:n]
        tk+=(1/f)*(1+jit*rng.standard_normal())
    return x+s
for kind in ["OR","IR"]:
  for amp in [0.15,0.2,0.3,0.5,1.0,2.0]:
    for jit in [0.02,0.03]:
      rpm=float(rng.choice([1730,1750,1772,1797]))
      xx=torch.tensor(synth(kind,rpm,amp,jit)[None,None],dtype=torch.float32)
      with torch.no_grad():
        o1=HandNet(rpm)(xx); o2,sc,s=Net(rpm)(xx,True)
      c=['N','IR','B','OR']
      flag='' if o1.argmax()==o2.argmax() else '  CHANGED'
      print(kind,amp,jit,'v1',c[int(o1.argmax())],'it1',c[int(o2.argmax())],'scores',sc.numpy().round(2),'s %.2f'%s,flag)
