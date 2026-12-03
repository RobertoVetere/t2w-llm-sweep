import numpy as np, torch, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for rpm in (200,500,1000,2000):
    n=iter1.Net(rpm); print(rpm,'slots',n.nh,'per class',(n.harm.weight>0).sum(1).tolist())
n=iter1.Net(500)
out,sc=n(X,return_scores=True)
print(out.numpy().round(2)); print(out.argmax(1).tolist(), d['y'].tolist())
# synthetic faults: impacts exciting a 4 kHz resonance + noise
from t2w_base import fault_orders
o=fault_orders(); fs=48000; t=np.arange(192000)/fs
rng=np.random.default_rng(0)
def synth(rpm,forder,mod=None,amp=1.0):
    fr=rpm/60; x=np.zeros_like(t); T=1/(forder*fr)
    times=np.arange(0,4,T)*(1+0.01*rng.standard_normal()*0)
    ir=np.exp(-800*t[:400])*np.sin(2*np.pi*4000*t[:400])
    for tk in times:
        i=int(tk*fs+rng.integers(-20,20)); 
        if i<0 or i+400>len(x): continue
        a=amp*(1+ (np.cos(2*np.pi*mod*tk) if mod else 0))
        x[i:i+400]+=a*ir
    return x+0.5*rng.standard_normal(len(t))
for rpm in (200,500,2000):
    n=iter1.Net(rpm)
    for name,fo,mod in [('IR',o['bpfi'],rpm/60),('B',2*o['bsf'],o['ftf']*rpm/60),('OR',o['bpfo'],None),('N',None,None)]:
        x=synth(rpm,fo,mod) if fo else 0.5*rng.standard_normal(len(t))
        out,sc=n(torch.tensor(x,dtype=torch.float32)[None,None],return_scores=True)
        print(rpm,name,out.numpy().round(2),['N','IR','B','OR'][out.argmax().item()])
