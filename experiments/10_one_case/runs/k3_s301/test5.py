import numpy as np, torch
from iter2 import Net
from t2w_base import HandNet, fault_orders, FS, WIN
o=fault_orders(); rng=np.random.default_rng(3)
def synth(kind, rpm, amp, jit=0.01, sharp=False):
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
C=['N','IR','B','OR']; ch=0; tot=0; bd={}
for kind in ["OR","IR","B"]:
  for amp in [0.15,0.2,0.3,0.5,1.0,2.0]:
    for jit in [0.01,0.02,0.03]:
      rpm=float(rng.choice([1730,1750,1772,1797]))
      xx=torch.tensor(synth(kind,rpm,amp,jit)[None,None],dtype=torch.float32)
      with torch.no_grad():
        o1=HandNet(rpm)(xx); o2,sc,s=Net(rpm)(xx,True)
      a,b=C[int(o1.argmax())],C[int(o2.argmax())]
      if kind!='B':
        tot+=1; ch+=a!=b
        if a!=b: print('CHANGED',kind,amp,jit,a,'->',b,sc.numpy().round(2),'s %.2f'%s)
      else: bd.setdefault(b,0); bd[b]+=1; print('B',amp,jit,'v1',a,'it2',b,'s %.2f'%s)
print('race decisions changed vs v1: %d/%d'%(ch,tot),'synthetic B predictions',bd)
