import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1, t2w_base as b
d=np.load('cases.npz'); Xh=d['X'][1:,0]
o=b.fault_orders(); fs=48000; N=192000; t=np.arange(N)/fs
rng=np.random.default_rng(0)
def impulses(rate, amp_fn, fres=7000, jitter=0.005):
    x=np.zeros(N); T=1/rate; tk=0.0
    ir=np.exp(-800*np.arange(400)/fs)*np.sin(2*np.pi*fres*np.arange(400)/fs)
    while tk<N/fs:
        k=int(tk*fs); 
        if k+400<N: x[k:k+400]+=amp_fn(tk)*ir
        tk+=T*(1+jitter*rng.standard_normal())
    return x
res={}
for rpm in [200,500,1000,2000]:
    fr=rpm/60
    kinds={
     'OR':impulses(o['bpfo']*fr, lambda t:1.0),
     'IR':impulses(o['bpfi']*fr, lambda t:0.6+0.4*np.cos(2*np.pi*fr*t)),
     'B':impulses(2*o['bsf']*fr, lambda t:np.clip(np.cos(2*np.pi*o['ftf']*fr*t),0,None)),
    }
    for k,s in kinds.items():
        for amp in [0.01,0.02]:
            ok=0
            for j in range(5):
                x=Xh[j]+amp*s
                net=iter1.Net(rpm)
                with torch.no_grad(): p=net(torch.tensor(x[None,None],dtype=torch.float32)).argmax(1).item()
                ok+= iter1.CLASSES[p]==k
            print(rpm,k,amp,f'{ok}/5')
print('debug')
rpm=200; fr=rpm/60
s=impulses(2*o['bsf']*fr, lambda t:np.clip(np.cos(2*np.pi*o['ftf']*fr*t),0,None))
for j in range(3):
    net=iter1.Net(rpm); x=torch.tensor((Xh[j]+0.02*s)[None,None],dtype=torch.float32)
    with torch.no_grad(): fam,c=net.scores(x); print(fam.numpy().round(2),c.numpy().round(2),net(x).numpy().round(2))
    with torch.no_grad(): fam,c=net.scores(torch.tensor((0.02*s)[None,None],dtype=torch.float32)); print(' pure',fam.numpy().round(2),c.numpy().round(2))
