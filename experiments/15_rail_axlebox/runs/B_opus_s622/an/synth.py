import numpy as np, torch, sys, math, importlib
sys.path.insert(0,'.')
import t2w_base as tb
import iter1
FS=48000; N=192000; rng=np.random.default_rng(1)
d=np.load('cases.npz'); H=d['X'][1:,0].astype(float)
def impulse_train(times, amps, fres, zeta=0.05):
    L=int(0.01*FS); t=np.arange(L)/FS
    h=np.exp(-zeta*2*np.pi*fres*t)*np.sin(2*np.pi*fres*t)
    x=np.zeros(N+L)
    for ti,a in zip(times,amps):
        i=int(ti*FS)
        if i<N: x[i:i+L]+=a*h
    return x[:N]
def fault(cls, rpm, fres, amp):
    fr=rpm/60; o=tb.fault_orders()
    if cls=='OR': f=o['bpfo']*fr*(1-0.01)
    elif cls=='IR': f=o['bpfi']*fr*(1-0.005)
    else: f=2*o['bsf']*fr*(1-0.015)
    T=1/f; n=int(4/T)+2
    times=np.cumsum(T*(1+0.01*rng.standard_normal(n)))-rng.uniform(0,T)
    times=times[times>0]
    if cls=='OR': a=np.ones(len(times))
    elif cls=='IR': a=np.maximum(np.cos(2*np.pi*fr*times),0)**1.5
    else:
        ph=rng.uniform(0,2*np.pi); a=np.maximum(np.cos(2*np.pi*o['ftf']*fr*times+ph),0)**1.5
    return impulse_train(times,a*amp,fres)
def background(rpm,k):
    if rpm==500: return H[k%5]
    x=0.004*rng.standard_normal(N)
    # random track impacts (non periodic)
    tt=np.sort(rng.uniform(0,4,int(40*4))); x+=impulse_train(tt,0.05*rng.exponential(1,len(tt)),rng.choice([9000,12000,15000]),0.03)
    x+=0.003*np.sin(2*np.pi*rpm/60*np.arange(N)/FS)
    return x
geoms={'22205':(15,0.17944,1.0,math.radians(12.3)),'6205':(9,0.3126,1.537,0.0),'NU_cyl':(14,0.15,1.0,0.0)}
res={}
for gname,g in geoms.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=g
    for rpm in (200,500,1000,2000):
        net=iter1.Net(rpm)
        for cls in ('N','IR','B','OR'):
            for amp in (0.01,0.03):
                preds=[]
                for k in range(3):
                    x=background(rpm,k)
                    if cls!='N': x=x+fault(cls,rpm,rng.choice([3000,7000]),amp)
                    with torch.no_grad(): out=net(torch.tensor(x[None,None],dtype=torch.float32))
                    preds.append(iter1.CLASSES[int(out.argmax())][0])
                if cls=='N' and amp>0.01: continue
                print(gname,rpm,cls,amp,''.join(preds))
