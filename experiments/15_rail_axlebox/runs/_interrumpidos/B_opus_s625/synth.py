import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
o=tb.fault_orders(); fs=48000; n=192000; t=np.arange(n)/fs
rng=np.random.default_rng(0)
def train(rate, amp_fn, fres=7000, slip=0.01):
    x=np.zeros(n); per=1/(rate*(1-slip)); tk=rng.uniform(0,per)
    ir=np.exp(-800*np.arange(600)/fs)*np.sin(2*np.pi*fres*np.arange(600)/fs)
    while tk<n/fs-0.02:
        i=int(tk*fs); x[i:i+600]+=amp_fn(tk)*ir; tk+=per*(1+0.005*rng.standard_normal())
    return x
for rpm in [200,500,1000,2000]:
    fr=rpm/60
    res=[]
    for cls in ['IR','B','OR']:
        for base in [1,4]:
            if cls=='OR': s=train(o['bpfo']*fr, lambda tk:1.0)
            if cls=='IR': s=train(o['bpfi']*fr, lambda tk:np.maximum(0,np.cos(2*np.pi*fr*tk))**1)
            if cls=='B': s=train(2*o['bsf']*fr, lambda tk:np.maximum(0,np.cos(2*np.pi*o['ftf']*fr*tk)))
            s=s/ s.std()
            for snr in [0.5,1.0]:
                xx=X[base]+snr*X[base].std()*s
                net=iter1.Net(rpm)
                with torch.no_grad(): out=net(torch.tensor(xx[None,None],dtype=torch.float32))
                res.append(f'{cls}/{base}/{snr}:{iter1.CLASSES[int(out.argmax())]}')
    print(rpm,' '.join(res))
