import numpy as np, torch, iter1, t2w_base as tb, math, sys
fs=48000; N=192000; t=np.arange(N)/fs
rng=np.random.default_rng(1); AMPS=[float(a) for a in sys.argv[1:]]
d=np.load('cases.npz'); bg=d['X'][1:,0].astype(float)
def train(f, amp_mod, fres=7000, ampl=1.0, slip=0.01, zeta=0.05):
    f=f*(1-slip*rng.uniform(0.3,1)); x=np.zeros(N)
    times=np.arange(rng.uniform(0,1/f),N/fs,1/f); times+=rng.normal(0,0.002/f,len(times))*f*0+rng.normal(0,0.01/f,len(times))
    L=int(0.004*fs); tk=np.arange(L)/fs; imp=np.exp(-zeta*2*np.pi*fres*tk)*np.sin(2*np.pi*fres*tk)
    for tt in times:
        i=int(tt*fs)
        if 0<=i<N-L: x[i:i+L]+=amp_mod(tt)*imp
    return ampl*x
def make(cls,rpm,snr_amp,bgi):
    o=tb.fault_orders(); fr=rpm/60
    base=bg[bgi]*0 + rng.normal(0,0.004,N) if bgi<0 else bg[bgi].copy()
    s=np.zeros(N)
    if cls==1: s=train(o['bpfi']*fr, lambda tt: 0.6+0.4*math.cos(2*math.pi*fr*tt))
    if cls==2: s=train(2*o['bsf']*fr, lambda tt: max(0,math.cos(2*math.pi*o['ftf']*fr*tt))**1.5)
    if cls==3: s=train(o['bpfo']*fr, lambda tt: 1.0)
    return base+snr_amp*s/ max(s.std(),1e-12)*0.004 if cls else base
geoms={'spherical':(15,0.17944,1.0,math.radians(12.3)),'ball6205':(9,0.3126,1.537,0.0)}
for gname,g in geoms.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=g
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm)
        try: v1=tb.Net(rpm)
        except Exception: v1=lambda x: torch.zeros(1,4)
        res=[];resv=[]
        for cls in [0,1,2,3]:
            for amp in AMPS:
                for bgi in [-1,0,3]:
                    x=torch.tensor(make(cls,rpm,amp,bgi)[None,None],dtype=torch.float32)
                    with torch.no_grad(): p=net(x).argmax(1).item(); pv=v1(x).argmax(1).item()
                    res.append((cls,p)); resv.append((cls,pv))
        def acc(r): 
            return ' '.join('c%d:%d/%d'%(c,sum(1 for a,b in r if a==c and b==c),sum(1 for a,b in r if a==c)) for c in range(4))
        print(gname,rpm,'iter1',acc(res),' confusions',[x for x in res if x[0]!=x[1]][:6],'| v1',acc(resv))
