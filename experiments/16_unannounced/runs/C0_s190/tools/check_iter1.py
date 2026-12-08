import sys; sys.path.insert(0,'/tmp/wsp16/C0_s190')
import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet, fault_orders, FS, WIN
d=np.load('/tmp/wsp16/C0_s190/cases.npz')
X=torch.tensor(d['X'][:,None,:]); rpm=int(d['rpm'][0])
net=Net(rpm); out,sc=net(X,return_scores=True)
print('cases logits\n',out.numpy().round(2)); print('pred',out.argmax(1).tolist())
assert torch.allclose(out[:,2], HandNet(rpm)(X)[:,2], atol=1e-5)  # B unchanged
# synthetic: healthy window + decaying 3.5 kHz resonance impulses at fault rate
o=fault_orders(); fr=rpm/60; t=np.arange(WIN)/FS; rng=np.random.default_rng(0)
def faulty(base, f, amp, mod=None):
    s=np.zeros(WIN); tk=np.arange(0,0.5,1/f)
    for tt in tk:
        a=amp*(1 if mod is None else 0.5*(1+np.cos(2*np.pi*mod*tt)))
        n0=int(tt*FS); n=np.arange(WIN-n0)
        s[n0:]+=a*np.exp(-n/FS*800)*np.sin(2*np.pi*3500*n/FS)
    return base+s
for name,f,mod in [('IR',o['bpfi']*fr,fr),('B',2*o['bsf']*fr,None),('OR',o['bpfo']*fr,None)]:
    for amp in [0.05,0.1,0.3]:
        xs=np.stack([faulty(d['X'][i],f,amp,mod) for i in range(5)]).astype(np.float32)
        o2=net(torch.tensor(xs[:,None,:]))
        print(name,amp,o2.argmax(1).tolist(),o2.numpy().round(1)[0])
