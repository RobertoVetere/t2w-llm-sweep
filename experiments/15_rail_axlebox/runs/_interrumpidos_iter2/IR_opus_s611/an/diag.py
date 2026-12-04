import numpy as np, torch, sys, math, importlib
sys.path.insert(0,'.')
import t2w_base as tb
mod=sys.argv[1]; geom=sys.argv[2]; rpm=float(sys.argv[3]); kind=sys.argv[4]; snr=float(sys.argv[5]) if len(sys.argv)>5 else 1.0
geoms={'sph':(15,0.17944,1.0,math.radians(12.3)),'ball6205':(9,0.3126,1.537,0),'cyl':(14,0.25,1.6,0)}
tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geoms[geom]
M=importlib.import_module(mod); o=tb.fault_orders(); print({k:round(v,4) for k,v in o.items()})
fs=48000; N=192000; t=np.arange(N)/fs; rng=np.random.default_rng(0)
def sig(kind,rpm,o,snr=1.0):
    fr=rpm/60; x=np.zeros(N)
    if kind!='N':
        f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr
        T=1/f; times=np.arange(0.01,4,T)*(1+0.005*rng.standard_normal()); times+=rng.normal(0,0.01*T,len(times))
        h=np.exp(-800*np.arange(600)/fs)*np.sin(2*np.pi*4200*np.arange(600)/fs)
        for tk in times:
            a={'IR':0.3+0.7*max(0,math.cos(2*math.pi*fr*tk)),'B':0.3+0.7*max(0,math.cos(2*math.pi*o['ftf']*fr*tk)),'OR':1}[kind]
            i=int(tk*fs)
            if i+600<N: x[i:i+600]+=a*h
        x*=snr
    x+=0.3*rng.standard_normal(N)+0.5*np.sin(2*np.pi*fr*t)+0.2*np.sin(2*np.pi*3*fr*t)
    return torch.tensor(x.astype(np.float32)[None,None])
net=M.Net(rpm)
x=sig(kind,rpm,o,snr) if kind!='real' else torch.tensor(np.load('cases.npz')['X'][int(snr):int(snr)+1])
if hasattr(net,'debug'):
    net.debug(x)
else:
  with torch.no_grad(): print(net(x))
