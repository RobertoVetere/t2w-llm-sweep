import numpy as np, torch, math, t2w_base as tb, iter1, iter2
d=np.load('cases.npz'); X=torch.tensor(d['X'])
np.set_printoptions(precision=2,suppress=True)
for M in (iter1,iter2):
    with torch.no_grad(): out=M.Net(500)(X)
    print(M.__name__, out.numpy().round(2), out.argmax(1).tolist())
fs=48000; N=192000; rng=np.random.default_rng(1)
def sim(rpm, kind, snr=0.5, fres=3500):
    fr=rpm/60; o=tb.fault_orders()
    f={'IR':o['bpfi'],'B':o['bsf'],'OR':o['bpfo'],'FLAT':1.0}[kind]*fr*(0.99 if kind!='FLAT' else 1)
    x=np.zeros(N); T=1/f; tk=rng.uniform(0,T)
    h=np.exp(-800*np.arange(600)/fs)*np.sin(2*np.pi*fres*np.arange(600)/fs)
    while tk<N/fs-0.02:
        amp=1.0
        if kind=='IR': amp=1+0.8*np.cos(2*np.pi*fr*tk)
        if kind=='B': amp=1+0.8*np.cos(2*np.pi*o['ftf']*fr*tk)
        i=int((tk+rng.normal(0,0.005*T if kind!='FLAT' else 0.0005*T))*fs)
        if 0<=i<N-600: x[i:i+600]+=amp*h
        tk+=T
    x=x/x.std()*snr + rng.normal(0,1,N)
    return torch.tensor(x,dtype=torch.float32).view(1,1,N)
for geom in [(15,0.17944,1.0,math.radians(12.3)),(9,0.3126,1.537,0.0),(14,0.2,1.3,0.0),(12,0.25,1.4,0.)]:
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    for rpm in [200,350,600,1200,2000]:
        r1=[];r2=[]
        for k in ['IR','B','OR','FLAT']:
            for snr in [0.5,0.15]:
                xx=sim(rpm,k,snr)
                with torch.no_grad():
                    r1.append(iter1.CLASSES[iter1.Net(rpm)(xx).argmax().item()])
                    r2.append(iter2.CLASSES[iter2.Net(rpm)(xx).argmax().item()])
        print(geom[0], rpm, 'iter1', r1, '| iter2', r2)
    n2=iter2.Net(500); print('  weights', n2.harm.weight.numpy().round(2))
