import sys, numpy as np, torch
sys.path.insert(0,'.')
import t2w_base as t, t2w_base as iter1
d=np.load('cases.npz'); X=d['X']
o=t.fault_orders(); fs=48000; N=192000; tt=np.arange(N)/fs
rng=np.random.default_rng(0)
def impulses(rate, fr, kind, amp):
    # impacts exciting a 5 kHz resonance, 1% jitter
    sig=np.zeros(N); tk=0.0; 
    while tk<N/fs:
        i=int(tk*fs)
        if i<N:
            a=amp
            if kind=='IR': a*=0.6+0.4*np.cos(2*np.pi*fr*tk)
            if kind=='B': a*=0.6+0.4*np.cos(2*np.pi*o['ftf']*fr*tk)
            sig[i]+=a
        tk+=1/rate*(1+0.01*rng.standard_normal())
    h=np.exp(-np.arange(400)/fs*800)*np.sin(2*np.pi*5000*np.arange(400)/fs)
    return np.convolve(sig,h)[:N]
names={'IR':'bpfi','OR':'bpfo','B':'bsf'}
for rpm in (200,500,1000,2000):
    fr=rpm/60; net=iter1.Net(rpm)
    for kind in ('IR','B','OR'):
        rate=o[names[kind]]*fr*(2 if kind=='B' else 1)
        res=[]
        for amp in (0.003,0.006,0.012):
            bg=X[1+rng.integers(5),0].astype(float)
            x=bg+impulses(rate,fr,kind,amp)
            out=net(torch.tensor(x,dtype=torch.float32).view(1,1,-1))
            res.append('%s %s'%(['N','IR','B','OR'][int(out.argmax())], out.numpy().round(1)[0]))
        print(rpm,kind,res)
    # null: healthy windows at this nominal rpm
    outs=[net(torch.tensor(X[i:i+1])).numpy().round(1)[0] for i in range(1,6)]
    print(rpm,'healthy max fault logit',max(o_[1:].max() for o_ in outs))
