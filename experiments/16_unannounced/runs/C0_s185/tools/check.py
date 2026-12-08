import sys; sys.path.insert(0,'/tmp/wsp16/C0_s185')
import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet, fault_orders
d=np.load('/tmp/wsp16/C0_s185/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(len(y)):
    x=torch.tensor(X[i]).view(1,1,-1)
    o,s=Net(float(R[i]))(x,True); o0=HandNet(float(R[i]))(x)
    print(i,y[i],R[i],o.numpy().round(2),o0.numpy().round(2))
# synthetic faults: impacts exciting a 3.5 kHz resonance, + healthy background
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs
o=fault_orders()
def burst(times,amp,mod=None):
    s=np.zeros(24000); 
    for tk in times:
        n=int(tk*fs)
        if n>=24000: break
        L=min(600,24000-n); tt=np.arange(L)/fs
        a=amp*(1 if mod is None else mod(tk))
        s[n:n+L]+=a*np.exp(-800*tt)*np.sin(2*np.pi*3500*tt)
    return s
fr=1750/60
for name,f,mod in [('IR',o['bpfi']*fr,lambda tk:0.6+0.4*np.cos(2*np.pi*fr*tk)),('OR',o['bpfo']*fr,None),('B',2*o['bsf']*fr,lambda tk:0.6+0.4*np.cos(2*np.pi*o['ftf']*fr*tk))]:
    for amp in [0.05,0.1,0.3]:
        x=X[0]+burst(np.arange(0,0.5,1/f)+rng.uniform(0,1e-4,int(0.5*f)+1),amp,mod)
        out=Net(1750.)(torch.tensor(x,dtype=torch.float32).view(1,1,-1))
        print(name,amp,out.numpy().round(2), 'std healthy',X[0].std().round(3))
