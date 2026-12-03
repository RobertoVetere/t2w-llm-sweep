import numpy as np,torch,iter1,t2w_base as tb
rng=np.random.default_rng(0); fs=48000; N=192000; t=np.arange(N)/fs
def sim(kind,rpm,snr=0.5,fres=2500):
    fr=rpm/60; o=tb.fault_orders()
    f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr
    x=np.zeros(N); T=1/f; tk=0
    while tk<N/fs:
        j=tk+0.01*T*rng.standard_normal(); i=int(j*fs)
        if 0<=i<N:
            amp=1.0
            if kind=='IR': amp=0.6+0.4*np.cos(2*np.pi*fr*j)
            if kind=='B': amp=0.6+0.4*np.cos(2*np.pi*o['ftf']*fr*j)
            L=min(600,N-i); tt=np.arange(L)/fs
            x[i:i+L]+=amp*np.exp(-800*tt)*np.sin(2*np.pi*fres*tt)
        tk+=T
    x=x/x.std()*snr+rng.standard_normal(N)
    return torch.tensor(x,dtype=torch.float32)[None,None]
for rpm in [200,500,1000,2000]:
    n=iter1.Net(rpm)
    for k in ['IR','B','OR']:
        print(rpm,k,[ (lambda o: (iter1.CLASSES[o.argmax()], [round(float(v),2) for v in o[1:]]))(n(sim(k,rpm,s))[0]) for s in [0.15,0.3,0.6]])
    fa=[int(n(torch.randn(1,1,N)).argmax()) for _ in range(20)]
    print(rpm,'noise argmax',fa)
