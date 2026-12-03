# synthetic sanity check (not used to set any parameter): impacts ringing a resonance at fault rates
import numpy as np, torch, t2w_base as tb, iter1
rng=np.random.default_rng(0); FS=48000; N=192000; t=np.arange(N)/FS
o=tb.fault_orders()
def ring(times,amp,fres=3500,z=0.03):
    x=np.zeros(N); n=int(0.01*FS); k=np.arange(n)/FS
    h=np.exp(-2*np.pi*fres*z*k)*np.sin(2*np.pi*fres*k)
    for tt,a in zip(times,amp):
        i=max(0,int(tt*FS)); m=min(n,N-i)
        if i<N and m>0: x[i:i+m]+=a*h[:m]
    return x
def sig(cls,rpm,snr):
    fr=rpm/60; x=rng.normal(0,1,N)
    x+=ring(np.arange(0,4,1/fr)+0.003,np.full(int(4*fr)+1,3.0),fres=1500)   # wheel out-of-round at 1x
    rt=rng.uniform(0,4,3); x+=ring(rt,np.full(3,30.0),fres=9000)           # rail joint impacts
    if cls:
        f={1:o['bpfi'],2:2*o['bsf'],3:o['bpfo']}[cls]*fr*(1+rng.normal(0,0.003))
        tt=np.arange(0,4,1/f); tt=tt+rng.normal(0,0.01/f,len(tt))           # 1% jitter (slip)
        a=np.full(len(tt),snr)
        if cls==1: a*=1+0.8*np.cos(2*np.pi*fr*tt)
        if cls==2: a*=1+0.8*np.cos(2*np.pi*o['ftf']*fr*tt)
        x+=ring(tt,a)
    return torch.tensor(x[None,None],dtype=torch.float32)
for rpm in [200,400,700,1000,1500,2000]:
    n1=iter1.Net(rpm); res=[]
    try: n0=tb.Net(rpm)
    except Exception: n0=lambda x: torch.tensor([[9.,0,0,0]])
    for cls in [0,1,2,3]:
        for snr in ([0] if cls==0 else [0.5,1.0,2.0]):
            x=sig(cls,rpm,snr); res.append('%d/%.0f:v1=%d it1=%d'%(cls,snr,n0(x).argmax().item(),n1(x).argmax().item()))
    print(rpm,' '.join(res))
