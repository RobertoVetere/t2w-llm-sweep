import numpy as np, torch, math, t2w_base as tb, iter1
fs=48000; N=192000; rng=np.random.default_rng(0)
def sim(rpm, kind, snr=0.5, fres=3500):
    fr=rpm/60; o=tb.fault_orders(); t=np.arange(N)/fs
    f={'IR':o['bpfi'],'B':o['bsf'],'OR':o['bpfo']}[kind]*fr*0.99   # 1% slip
    x=np.zeros(N); T=1/f; tk=rng.uniform(0,T)
    h=np.exp(-800*np.arange(600)/fs)*np.sin(2*np.pi*fres*np.arange(600)/fs)
    while tk<N/fs-0.02:
        amp=1.0
        if kind=='IR': amp=1+0.8*np.cos(2*np.pi*fr*tk)
        if kind=='B': amp=1+0.8*np.cos(2*np.pi*o['ftf']*fr*tk)
        i=int((tk+rng.normal(0,0.005*T))*fs)
        if 0<=i<N-600: x[i:i+600]+=amp*h
        tk+=T
    x=x/x.std()*snr + rng.normal(0,1,N)
    return torch.tensor(x,dtype=torch.float32).view(1,1,N)
for geom in [(15,0.17944,1.0,math.radians(12.3)),(9,0.3126,1.537,0.0),(14,0.2,1.3,0.0)]:
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    for rpm in [200,600,1800]:
        net=iter1.Net(rpm); res=[]
        for k in ['IR','B','OR']:
            with torch.no_grad(): out=net(sim(rpm,k))
            res.append((k, iter1.CLASSES[out.argmax().item()], out[0].numpy().round(1).tolist()))
        print(geom[0], rpm, res)
