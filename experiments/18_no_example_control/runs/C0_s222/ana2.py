import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(5):
    x=torch.tensor(X[i:i+1,None]); n=iter1.Net(float(R[i])); v=tb.HandNet(float(R[i]))
    with torch.no_grad(): print(i, n(x).numpy().round(2), v(x).numpy().round(2))
# synthetic faults: decaying resonance bursts at rate f, optional AM, added to healthy window
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs
def burst(rate, amp, am=None, slip=0.0, fres=3500):
    s=np.zeros(24000); tk=0.0
    while tk<0.5:
        k=int(tk*fs); a=amp*(1 if am is None else 0.5*(1+np.cos(2*np.pi*am*tk)))
        n=np.arange(min(400,24000-k)); s[k:k+len(n)]+=a*np.exp(-n/60)*np.sin(2*np.pi*fres*n/fs)
        tk+=1/rate*(1+slip*rng.standard_normal())
    return s
o=tb.fault_orders(); std=X.std()
for nm,cls,orde,am in [('B',2,2*o['bsf'],o['ftf']),('Bnoam',2,2*o['bsf'],None),('IR',1,o['bpfi'],1.0),('OR',3,o['bpfo'],None)]:
    res=[]
    for amp in [4,8,16]:
        pv=[];pn=[]
        for i in range(5):
            fr=R[i]/60; s=X[i]+amp*std*burst(orde*fr, 1.0, None if am is None else am*fr, 0.01)
            x=torch.tensor(s[None,None].astype(np.float32))
            with torch.no_grad():
                pv.append(int(tb.HandNet(float(R[i]))(x).argmax())); pn.append(int(iter1.Net(float(R[i]))(x).argmax()))
        res.append((amp,pv,pn))
    print(nm,res)
