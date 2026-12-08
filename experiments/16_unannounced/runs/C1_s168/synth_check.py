# Synthetic sanity check (not used to set any weight): impulse trains exciting a 3.5 kHz resonance.
import numpy as np, torch, t2w_base as tb, iter1
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs
o=tb.fault_orders()
def sig(rate, fr, am=False, jitter=0.01):
    x=np.zeros(24000); tt=0.0
    ir=np.exp(-np.arange(400)/60)*np.sin(2*np.pi*3500*np.arange(400)/fs)
    while tt<0.5:
        n=int(tt*fs); a=(1+np.cos(2*np.pi*fr*tt))/2 if am else 1
        if n<24000-400: x[n:n+400]+=a*ir
        tt+=(1+jitter*rng.standard_normal())/rate
    return x+0.3*rng.standard_normal(24000)
for rpm in (1730,1797):
    fr=rpm/60; net=iter1.Net(rpm); v1=tb.HandNet(rpm)
    for name,rate,am in [('IR',o['bpfi']*fr,True),('OR',o['bpfo']*fr,False),('B',2*o['bsf']*fr,True),('noise',None,False)]:
        x=sig(rate,fr if name!='B' else o['ftf']*fr,am) if rate else rng.standard_normal(24000)
        xt=torch.tensor(x[None,None],dtype=torch.float32)
        out=net(xt)[0].numpy(); print(rpm,name,tb.CLASSES[out.argmax()],np.round(out,2),'v1',tb.CLASSES[v1(xt)[0].argmax()])
