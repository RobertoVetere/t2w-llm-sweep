import numpy as np, torch, math, importlib, t2w_base as tb
import iter1
rng=np.random.default_rng(0); FS=48000; N=192000; t=np.arange(N)/FS
def sim(kind,rpm,snr_amp=1.0,slip=0.01):
    fr=rpm/60; o=tb.fault_orders()
    x=rng.normal(0,1,N)
    if kind=='N': return x
    f={'IR':o['bpfi'],'OR':o['bpfo'],'B':2*o['bsf']}[kind]*fr*(1-slip if kind!='IR' else 1)
    times=np.arange(0.1/fr*rng.random(),N/FS,1/f)
    times+=rng.normal(0,0.002/f,len(times))  # jitter
    amp=np.ones(len(times))
    if kind=='IR': amp=0.6+0.4*np.cos(2*np.pi*fr*times)
    if kind=='B': amp=0.6+0.4*np.cos(2*np.pi*o['ftf']*fr*times)
    s=np.zeros(N); fres=rng.choice([3500,8000,12000]); tt=np.arange(int(0.004*FS))/FS
    imp=np.exp(-tt*900)*np.sin(2*np.pi*fres*tt)
    for ti,a in zip(times,amp):
        i=int(ti*FS)
        if i+len(imp)<N: s[i:i+len(imp)]+=a*imp
    return x+snr_amp*s*(1+0.3*np.sin(2*np.pi*fr*t))
def run(geom):
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm); res={}
        for kind in ['N','IR','B','OR']:
            preds=[]
            for r in range(6):
                x=torch.tensor(sim(kind,rpm,1.5)[None,None],dtype=torch.float32)
                preds.append(iter1.CLASSES[net(x).argmax().item()])
            res[kind]=preds
        print(geom[:2],rpm,res)
run((15,0.17944,1.0,math.radians(12.3)))
run((9,0.3126,1.537,0.))
run((14,0.12,1.0,0.))   # cylindrical-like
