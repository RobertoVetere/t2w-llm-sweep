# Synthetic sanity check (not used to set any weight): healthy window + simulated defect impacts.
import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); o=tb.fault_orders(); fs=48000; t=np.arange(24000)/fs
rng=np.random.default_rng(0)
def impacts(rate, amp, mod=None, jitter=0.01):
    x=np.zeros(24000); k=0; tt=rng.uniform(0,1/rate)
    while tt<0.5:
        a=amp*(1 if mod is None else 0.5*(1+np.cos(2*np.pi*mod*tt)))
        n=int(tt*fs); m=np.arange(24000-n)
        x[n:]+=a*np.exp(-m/fs*800)*np.sin(2*np.pi*4000*m/fs)
        tt+=1/rate*(1+jitter*rng.standard_normal())
    return x
for cls,amps in [("B",[0.2,0.4,0.8]),("IR",[0.2,0.4,0.8]),("OR",[0.2,0.4,0.8])]:
    for A in amps:
        res=[]
        for i in range(5):
            r=int(d['rpm'][i]); fr=r/60
            if cls=="B": s=impacts(2*o['bsf']*fr,A,mod=o['ftf']*fr,jitter=0.03)
            elif cls=="IR": s=impacts(o['bpfi']*fr,A,mod=fr)
            else: s=impacts(o['bpfo']*fr,A)
            x=torch.tensor((d['X'][i]+s)[None,None],dtype=torch.float32)
            with torch.no_grad():
                res.append((int(tb.HandNet(r)(x).argmax()), int(iter1.Net(r)(x).argmax())))
        print(cls,A,"v1/iter1 preds:",res)
