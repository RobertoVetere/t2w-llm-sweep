import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(5):
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad(): o=iter1.Net(float(R[i]))(x); o1=tb.HandNet(float(R[i]))(x)
    print(i,y[i],np.round(o.numpy(),2),np.round(o1.numpy(),2))
# synthetic sanity: impulses at 2xBSF exciting 4 kHz resonance, plus noise
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs
for name,mult in [('B',2*tb.fault_orders()['bsf']),('IR',tb.fault_orders()['bpfi']),('OR',tb.fault_orders()['bpfo'])]:
    f=mult*1750/60; s=np.zeros(24000)
    for t0 in np.arange(0,0.5,1/f):
        k=t>=t0; s[k]+=np.exp(-800*(t[k]-t0))*np.sin(2*np.pi*4000*(t[k]-t0))
    for a in [0.05,0.1,0.2]:
        xx=torch.tensor(X[0]+a*s*X[0].std()/s.std()*5,dtype=torch.float32).view(1,1,-1)
        with torch.no_grad(): o=iter1.Net(1750.)(xx); o1=tb.HandNet(1750.)(xx)
        print(name,a,np.round(o.numpy(),2),'v1',np.round(o1.numpy(),2))
