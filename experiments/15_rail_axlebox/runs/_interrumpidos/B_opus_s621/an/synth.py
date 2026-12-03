import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1, t2w_base as tb
d=np.load('cases.npz'); noise=d['X'][2,0].astype(float)
fs=48000; N=192000; t=np.arange(N)/fs; o=tb.fault_orders()
rng=np.random.default_rng(0)
def train(rate,mod=None,amp=1.0,fres=8000):
    x=np.zeros(N); T=1/rate; k=0; tt=rng.uniform(0,T)
    while tt<N/fs:
        i=int(tt*fs); a=amp*(mod(tt) if mod else 1)
        n=np.arange(min(400,N-i)); x[i:i+len(n)]+=a*np.exp(-n/fs*1500)*np.sin(2*np.pi*fres*n/fs)
        tt+=T*(1+0.005*rng.standard_normal())
    return x
for rpm in [200,500,1000,2000]:
    fr=rpm/60; net=iter1.Net(rpm)
    sig={'N':np.zeros(N),
     'IR':train(o['bpfi']*fr*0.99,lambda tt:0.6+0.4*np.cos(2*np.pi*fr*tt)),
     'OR':train(o['bpfo']*fr*0.99),
     'B':train(2*o['bsf']*fr*0.99,lambda tt:0.5+0.5*np.cos(2*np.pi*o['ftf']*fr*0.99*tt))}
    for amp in [0.01,0.02,0.04]:
        row=[]
        for k,v in sig.items():
            x=torch.tensor((noise+amp*v)[None,None],dtype=torch.float32)
            with torch.no_grad(): out=net(x)[0]; out0=tb.Net(rpm)(x)[0]
            row.append('%s->%s(v1 %s)'%(k,iter1.CLASSES[out.argmax()],tb.CLASSES[out0.argmax()]))
        print(rpm,amp,' '.join(row))
