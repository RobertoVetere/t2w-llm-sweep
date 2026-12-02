import numpy as np, torch
from t2w_base import HandNet, fault_orders, FS, WIN
import iter1, iter2
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        print(i,y[i],[n(R[i])(x).numpy().round(2).tolist()[0] for n in (iter1.Net,iter2.Net)])
# synthetic faults: impulse trains exciting a resonance, with physical modulations
o=fault_orders(); rng=np.random.default_rng(0); t=np.arange(WIN)/FS
def burst(times, fres, amp):
    s=np.zeros(WIN)
    for tk,a in zip(times,amp):
        m=t>=tk; tau=t[m]-tk; s[m]+=a*np.exp(-800*tau)*np.sin(2*np.pi*fres*tau)
    return s
res={'IR':[0,0,0,0],'OR':[0,0,0,0],'B':[0,0,0,0],'N':[0,0,0,0]}
for trial in range(40):
    rpm=rng.choice([1730,1750,1772,1797]); fr=rpm/60
    fres=rng.uniform(2000,9000); snr=rng.uniform(0.3,3)
    for cls in res:
        if cls=='IR': f=o['bpfi']*fr; tk=np.arange(0,0.5,1/f)+rng.uniform(0,1/f); amp=1+0.8*np.cos(2*np.pi*fr*tk)
        if cls=='OR': f=o['bpfo']*fr; tk=np.arange(0,0.5,1/f)+rng.uniform(0,1/f); amp=np.ones_like(tk)
        if cls=='B':
            f=o['bsf']*fr*rng.uniform(0.95,1.0)*(2 if rng.random()<.5 else 1); tk=np.arange(0,0.5,1/f)+rng.uniform(0,1/f); amp=np.clip(np.cos(2*np.pi*o['ftf']*fr*tk+rng.uniform(0,6.3)),0,None)
        if cls=='N': tk=np.array([]); amp=tk
        tk=tk+rng.normal(0,1e-4,len(tk))
        s=burst(tk,fres,amp)+np.sin(2*np.pi*fr*t)*0.5+rng.normal(0,1/snr*0.3,WIN)
        x=torch.tensor(s,dtype=torch.float32).view(1,1,-1)
        with torch.no_grad():
            p=[int(HandNet(rpm)(x).argmax()), int(iter1.Net(rpm)(x).argmax()), int(iter2.Net(rpm)(x).argmax())]
        tgt={'N':0,'IR':1,'B':2,'OR':3}[cls]
        for j in range(3): res[cls][j]+=p[j]==tgt
        res[cls][3]+=1
print('correct v1/iter1/iter2/total',res)
