import numpy as np, torch, sys, math, importlib
sys.path.insert(0,'.')
import t2w_base as tb, iter2
fs=48000; N=192000; t=np.arange(N)/fs
rng=np.random.default_rng(0)
def sig(kind,rpm,o,snr=1.0):
    fr=rpm/60; x=np.zeros(N)
    if kind!='N':
        f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr
        T=1/f; times=np.arange(0.01,4,T)*(1+0.005*rng.standard_normal())  # slip
        times+= rng.normal(0,0.01*T,len(times))
        h=np.exp(-800*np.arange(600)/fs)*np.sin(2*np.pi*4200*np.arange(600)/fs)
        for tk in times:
            if kind=='IR': a=0.3+0.7*max(0,math.cos(2*math.pi*fr*tk))
            elif kind=='B': a=0.3+0.7*max(0,math.cos(2*math.pi*o['ftf']*fr*tk))
            else: a=1
            i=int(tk*fs)
            if i+600<N: x[i:i+600]+=a*h
        x*=snr
    x+=0.3*rng.standard_normal(N)+0.5*np.sin(2*np.pi*fr*t)+0.2*np.sin(2*np.pi*3*fr*t)
    return x.astype(np.float32)
geoms={'sph':(15,0.17944,1.0,math.radians(12.3)),'ball6205':(9,0.3126,1.537,0),'cyl':(14,0.25,1.6,0)}
d=np.load('cases.npz'); H=d['X'][1:]
sel=sys.argv[1:]
for g,(nb,db,dp,an) in [(k,v) for k,v in geoms.items() if k in sel]:
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=nb,db,dp,an
    importlib.reload(iter2); o=tb.fault_orders()
    for rpm in [int(r) for r in __import__("os").environ.get("RPMS","200 500 1000 2000").split()]:
        net=iter2.Net(rpm); res=[]
        for kind in ('N','IR','B','OR'):
            for snr in (1.0,0.4):
                with torch.no_grad(): out=net(torch.tensor(sig(kind,rpm,o,snr)[None,None]))
                res.append(f"{kind}{snr}:{['N','IR','B','OR'][out.argmax().item()]}({out.max().item()-out[0,0].item():.1f})")
        with torch.no_grad(): hh=net(torch.tensor(H)).numpy()
        fa=(hh.argmax(1)!=0).sum(); mx=(hh[:,1:].max(1)).max()
        print(g,rpm,' '.join(res),'| real healthy FA',fa,'max fault logit %.2f'%mx)
