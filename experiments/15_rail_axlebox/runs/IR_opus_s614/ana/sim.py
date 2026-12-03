import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import t2w_base as tb, importlib
import iter1
rng=np.random.default_rng(0)
FS=48000;N=192000
GEOMS={'FAG22205':(15,0.17944,1.0,math.radians(12.3)),'SKF6205':(9,0.3126,1.537,0.0),'NU-cyl':(13,0.2,1.2,0.0)}
def sim(kind,rpm,snr,o):
    fr=rpm/60;t=np.arange(N)/FS
    x=rng.normal(0,1,N)
    # healthy extras: shaft harmonics modulation of noise and sporadic shocks
    x+=0.3*np.sin(2*np.pi*fr*t)
    for _ in range(rng.integers(0,4)):
        p=rng.integers(0,N-2000);x[p:p+2000]+=rng.uniform(5,30)*np.exp(-np.arange(2000)/150)*np.sin(2*np.pi*rng.uniform(2e3,15e3)*np.arange(2000)/FS)
    if kind=='N':return x
    f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr
    imp=np.zeros(N);tt=0.0+rng.uniform(0,1/f)
    while tt<N/FS:
        i=int(tt*FS)
        if kind=='IR':a=1+0.8*np.cos(2*np.pi*fr*tt)
        elif kind=='B':a=1+0.8*np.cos(2*np.pi*o['ftf']*fr*tt)
        else:a=1
        imp[i]+=a; tt+=1/f*(1+rng.normal(0,0.005))
    fres=rng.choice([3500,7000,12000]);h=np.exp(-np.arange(400)/40)*np.sin(2*np.pi*fres*np.arange(400)/FS)
    s=np.convolve(imp,h)[:N]
    s*=snr/np.sqrt((s**2).mean())
    return x+s
res={}
for g,(nb,d,p,a) in GEOMS.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=nb,d,p,a
    o=tb.fault_orders()
    for rpm in [200,500,1000,2000]:
        n=iter1.Net(rpm)
        try: v=tb.Net(rpm)
        except Exception: v=None
        for kind in ['N','IR','B','OR']:
            for snr in [0.1,0.3]:
                if kind=='N' and snr==0.3:continue
                X=torch.tensor(np.stack([sim(kind,rpm,snr,o) for _ in range(4)])[:,None].astype(np.float32))*0.01
                with torch.no_grad():
                    p1=n(X).argmax(1).tolist();p0=v(X*100).argmax(1).tolist() if v else [0]*4
                print(g,rpm,kind,snr,'iter1',''.join('NIBO'[q] for q in p1),'v1',''.join('NIBO'[q] for q in p0),flush=True)
