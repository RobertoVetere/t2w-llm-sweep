import numpy as np, torch, math, importlib, sys
import t2w_base as tb, iter1
FS=48000; N=192000
def sim(kind, rpm, amp, rng, noise=1.0):
    o=tb.fault_orders(); fr=rpm/60; t=np.arange(N)/FS
    x=rng.standard_normal(N)*noise
    if kind=='N': return x
    rate={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr*(1-0.005*rng.random())
    times=np.cumsum(1/rate*(1+0.01*rng.standard_normal(int(rate*4)+5)))
    times=times[times<4]
    fres=rng.uniform(3000,9000)
    imp=np.exp(-np.arange(400)/FS*800)*np.sin(2*np.pi*fres*np.arange(400)/FS)
    for tt in times:
        if kind=='IR': a=max(0,np.cos(2*np.pi*fr*tt))**1.5
        elif kind=='B': a=max(0,np.cos(2*np.pi*o['ftf']*fr*tt))**1.5
        else: a=1
        i=int(tt*FS)
        seg=imp[:N-i]; x[i:i+len(seg)]+=amp*a*seg
    return x
def run(geom, amps=(0.5,1,2,4)):
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom; importlib.reload(iter1)
    rng=np.random.default_rng(1)
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm)
        res=[]
        for kind in ['N','IR','B','OR']:
            for amp in (amps if kind!='N' else [0]*3):
                x=torch.tensor(sim(kind,rpm,amp,rng)*1e-3,dtype=torch.float32)[None,None]
                with torch.no_grad(): p=net(x).argmax(1).item()
                res.append(f"{kind}{amp}:{'NIBO'[p]}")
        print(rpm,' '.join(res))
if __name__=="__main__": print("FAG"); run((15,0.17944,1.0,math.radians(12.3)))
# 22205 spherical'); run((15,0.17944,1.0,math.radians(12.3)))
if __name__=="__main__": print("SKF"); run((9,0.3126,1.537,0.))
# 6205 ball'); run((9,0.3126,1.537,0.))
if __name__=="__main__": print("cyl"); run((14,0.2,1.2,0.))
# roller NU-ish'); run((14,0.2,1.2,0.))
