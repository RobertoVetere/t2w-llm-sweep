import numpy as np, torch, t2w_base as tb, iter1, time
fs=48000; o=tb.fault_orders(); rng=np.random.default_rng(0)
def sig(rpm,kind,amp=1.0):
    fr=rpm/60; t=np.arange(192000)/fs; x=rng.normal(0,1,len(t))*0.3
    f={'IR':o['bpfi'],'OR':o['bpfo'],'B':2*o['bsf']}.get(kind)
    if kind=='Normal': return x
    f=f*fr*(1+0.005*rng.normal())
    # impulses at f with resonance 8kHz
    imp=np.zeros(len(t)); pos=np.arange(0,len(t),fs/f)+rng.uniform(0,10); 
    for p in pos:
        j=int(p)+ (rng.integers(-3,4)); imp[j%len(t)]=1
    k=np.arange(400); h=np.exp(-k/40)*np.sin(2*np.pi*8000*k/fs)
    r=np.convolve(imp,h)[:len(t)]
    mod=1+ (np.cos(2*np.pi*fr*t) if kind=='IR' else 0)
    if kind=='B': mod=1+np.cos(2*np.pi*o['ftf']*fr*t)
    return x+amp*2*r*mod
for rpm in [200,500,1000,2000]:
    t0=time.time(); n=iter1.Net(rpm); tt=time.time()-t0
    for kind in ['Normal','IR','OR','B']:
        x=torch.tensor(sig(rpm,kind),dtype=torch.float32)[None,None]
        with torch.no_grad(): print(rpm,kind,n(x).numpy().round(1),'%.1fs'%tt)
