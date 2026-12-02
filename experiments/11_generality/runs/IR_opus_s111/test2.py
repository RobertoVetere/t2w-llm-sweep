import numpy as np, torch, t2w_base as tb, iter1, iter2
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None]); a=iter2.Net(float(rpm[i]))(x)[0]; b=iter1.Net(float(rpm[i]))(x)[0]
    print(i,y[i],a.numpy().round(2),'pred',int(a.argmax()),'same as iter1',torch.equal(a,b))
# synthetic fault signals (not cases): impact train at fault freq exciting 4 kHz resonance + noise
o=tb.fault_orders(); rng=np.random.default_rng(0); t=np.arange(24000)/48000
def synth(rpm,ffault,mod=None):
    fr=rpm/60; x=np.zeros(24000)
    for k in range(int(0.5*ffault)+1):
        n=int((k+0.02*rng.standard_normal())/ffault*48000)
        if 0<=n<24000-400:
            amp=1.0 if mod is None else 1+0.8*np.cos(2*np.pi*fr*n/48000)
            tt=np.arange(400)/48000; x[n:n+400]+=amp*np.exp(-1500*tt)*np.sin(2*np.pi*4000*tt)
    return (x+0.15*rng.standard_normal(24000)).astype(np.float32)
for r in [600,1730,1797,3000,3600,6000]:
    fr=r/60; row=[]
    for name,f,mod in [('N',None,None),('IR',o['bpfi'],1),('B',2*o['bsf'],None),('OR',o['bpfo'],None)]:
        x=(0.15*rng.standard_normal(24000)).astype(np.float32) if f is None else synth(r,f*fr,mod)
        out=iter2.Net(float(r))(torch.tensor(x[None,None]))[0]
        row.append((name,tb.CLASSES[int(out.argmax())],out.numpy().round(1).tolist()))
    print(r,row)
for r in [60,100,300]:
    print(r, iter2.Net(float(r))(torch.zeros(1,1,24000)+torch.randn(1,1,24000))[0].numpy().round(2))
