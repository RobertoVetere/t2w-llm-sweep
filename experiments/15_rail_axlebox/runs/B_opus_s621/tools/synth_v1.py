import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s621')
import numpy as np, torch, iter1, t2w_base as t
d=np.load('/tmp/wsp15/B_opus_s621/cases.npz'); rng=np.random.default_rng(0)
o=t.fault_orders(); fs=48000; n=192000; tt=np.arange(n)/fs
def train(rate, mod=None, amp=0.01, fres=8000, slip=0.01):
    x=np.zeros(n); per=1/(rate*(1-slip)); k=0; tk=rng.uniform(0,per)
    ring=np.exp(-np.arange(400)/60)*np.sin(2*np.pi*fres*np.arange(400)/fs)
    while tk<n/fs-0.01:
        i=int(tk*fs); a=amp*(mod(tk) if mod else 1); x[i:i+400]+=a*ring; tk+=per*(1+0.01*rng.standard_normal())
    return x
for rpm in [200,500,1000,2000]:
    fr=rpm/60
    for name,rate,mod in [('OR',o['bpfo']*fr,None),('IR',o['bpfi']*fr,lambda s:0.6+0.4*np.cos(2*np.pi*fr*s)),
                          ('B',2*o['bsf']*fr,lambda s:np.maximum(np.cos(2*np.pi*o['ftf']*fr*s),0))]:
        for base in [1,2]:
            x=d['X'][base,0]+train(rate,mod,amp=0.006)
            out,s=(t.Net(rpm)(torch.tensor(x[None,None],dtype=torch.float32)),{"cage":torch.tensor(0.)})
            print(rpm,name,base,iter1.CLASSES[out.argmax(1).item()],np.round(out.numpy()[0],2),'cage %.1f'%s['cage'].item())
