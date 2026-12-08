import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C0_s181')
import t2w_base as tb, iter1
d=np.load('/tmp/wsp16/C0_s181/cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
x=torch.tensor(X[:,None,:])
with torch.no_grad():
    a=tb.HandNet(float(rpm[0]))(x); b=iter1.Net(float(rpm[0]))(x)
print(a.numpy().round(3)); print(b.numpy().round(3)); print('pred',b.argmax(1).tolist(),'true',y.tolist())
print('B identical', torch.allclose(a[:,2],b[:,2],atol=1e-5))
# synthetic sanity: IR / OR impulse trains (physics check, not tuning)
fr=1750/60; o=tb.fault_orders(); t=np.arange(24000)/48000; rng=np.random.default_rng(0)
def train(f, mod):
    s=np.zeros_like(t); ring=np.exp(-t[:200]*800)*np.sin(2*np.pi*4000*t[:200])
    for tk in np.arange(0,0.5,1/f):
        i=int(tk*48000); amp=1+0.5*np.cos(2*np.pi*fr*tk) if mod else 1
        s[i:i+200]+=amp*ring[:len(s[i:i+200])]
    return s
for name,f,mod in [('IR',o['bpfi']*fr,1),('OR',o['bpfo']*fr,0),('B',o['bsf']*2*fr,0)]:
    for gain in [0.3,1.0]:
        sig=X[0]+gain*np.std(X[0])*train(f,mod)/np.std(train(f,mod))
        with torch.no_grad(): out=iter1.Net(1750)(torch.tensor(sig[None,None,:],dtype=torch.float32))
        print(name,gain,out.numpy().round(2),tb.CLASSES[out.argmax().item()])
