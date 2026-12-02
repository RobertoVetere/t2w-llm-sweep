import sys; sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
import numpy as np, torch
from iter1 import Net
from t2w_base import fault_orders
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs; rpm=1750; fr=rpm/60; o=fault_orders()
def train(f, mod=None, A=1.0):
    x=np.zeros_like(t); h=np.exp(-t[:200]*800)*np.sin(2*np.pi*3500*t[:200])
    for k in np.arange(0,0.5,1/f):
        g=1.0 if mod is None else mod(k)
        i=int(k*fs); x[i:i+200]+=A*g*h[:len(x[i:i+200])]
    return x
noise=0.05*rng.standard_normal(len(t))
cases={'OR':train(o['bpfo']*fr)+noise,
 'B(FTF mod)':train(o['bsf']*2*fr,lambda k:0.5+0.5*np.cos(2*np.pi*o['ftf']*fr*k))+noise,
 'IR':train(o['bpfi']*fr,lambda k:np.maximum(np.cos(2*np.pi*fr*k),0))+noise,
 'unbalance 1x':0.5*np.sin(2*np.pi*fr*t)+noise,
 'AM resonance at 1x (looseness)':(1+np.cos(2*np.pi*fr*t))*0.05*rng.standard_normal(len(t))+noise}
for n,x in cases.items():
    print(n,np.round(Net(rpm)(torch.tensor(x,dtype=torch.float32).view(1,1,-1))[0].numpy(),2))
