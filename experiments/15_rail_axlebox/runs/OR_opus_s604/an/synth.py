import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s604')
import iter1, t2w_base as tb
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz'); X=torch.tensor(d['X'])
rng=np.random.default_rng(0); fs=48000; N=192000; t=np.arange(N)/fs
o=tb.fault_orders()
def train(f, mod=None, fres=3500, amp=1.0, slip=0.01):
    x=np.zeros(N); T=1/f; tk=0.0
    while tk<N/fs:
        i=int(tk*fs)
        if i<N:
            a=amp*(1 if mod is None else (1+np.cos(2*np.pi*mod*tk))/2)
            x[i]+=a
        tk+=T*(1+slip*rng.standard_normal())
    h=np.exp(-np.arange(400)/fs*800)*np.sin(2*np.pi*fres*np.arange(400)/fs)
    return np.convolve(x,h)[:N]
np.set_printoptions(precision=2,suppress=True)
for rpm in [200,500,1000,2000]:
    fr=rpm/60; net=iter1.Net(rpm)
    base=X[1,0].numpy().astype(float)   # healthy background
    sig={'IR':train(o['bpfi']*fr,mod=fr),'B':train(2*o['bsf']*fr,mod=o['ftf']*fr),'OR':train(o['bpfo']*fr)}
    res=[]
    for k,s in sig.items():
        s=s/np.std(s)*np.std(base)*0.5
        xx=torch.tensor((base+s)[None,None],dtype=torch.float32)
        res.append((k, net(xx)[0].numpy()))
    hh=net(X[1:]).argmax(1).numpy(); mx=net(X[1:])[:,1:].max().item()
    print(rpm, res, 'healthy pred',hh,'max fault logit %.2f'%mx)
