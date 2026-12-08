# synthetic impulse trains (resonance 4 kHz, decaying) at each defect frequency + noise
import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C1_s167')
import iter1, t2w_base as tb
rng=np.random.default_rng(0); fs=48000; rpm=1750; fr=rpm/60; o=tb.fault_orders()
t=np.arange(24000)/fs; ir=np.exp(-800*np.arange(300)/fs)*np.sin(2*np.pi*4000*np.arange(300)/fs)
for name,f,mod in [('IR',o['bpfi']*fr,True),('OR',o['bpfo']*fr,False),('B',2*o['bsf']*fr,False)]:
    x=np.zeros(24000); n=np.arange(0,0.5,1/f)
    for tk in n:
        k=int(tk*fs); a=(1+0.5*np.cos(2*np.pi*fr*tk)) if mod else 1
        x[k:k+300]+= a*ir[:len(x[k:k+300])]
    x=x+0.3*rng.standard_normal(24000)
    out=iter1.Net(rpm)(torch.tensor(x[None,None],dtype=torch.float32))[0]
    print(name, np.round(out.numpy(),2))
