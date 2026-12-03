import sys, math; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1, t2w_base as tb
rng=np.random.default_rng(0)
SNR=float(sys.argv[1])
FS=48000; N=192000; t=np.arange(N)/FS
def sig(kind,rpm,snr=0.5,geom=None):
    o=tb.fault_orders(); fr=rpm/60
    x=rng.normal(0,1,N)
    if kind=='N': return x
    if kind=='IR': f=o['bpfi']*fr; mod=lambda tt:1+0.8*np.cos(2*np.pi*fr*tt)
    if kind=='OR': f=o['bpfo']*fr; mod=lambda tt:1.0
    if kind=='B': f=2*o['bsf']*fr; mod=lambda tt:np.clip(np.cos(2*np.pi*o['ftf']*fr*tt),0,None)+0.1
    slip=1+rng.uniform(-0.01,0.01)
    imp=np.zeros(N); T0=1/(f*slip); tk=rng.uniform(0,T0)
    while tk<N/FS:
        i=int(tk*FS); imp[i]+=mod(tk); tk+=T0*(1+rng.normal(0,0.005))
    fres=rng.uniform(3000,15000); h=np.exp(-800*t[:400])*np.sin(2*np.pi*fres*t[:400])
    s=np.convolve(imp,h)[:N]; s/= s.std()
    return x+snr*s*3
for geom in [None,(9,0.3126,1.537,0.0)]:
    if geom: tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    print('geom',geom or 'axlebox', tb.fault_orders())
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm)
        try: v1=tb.Net(rpm)
        except Exception: v1=None
        row=[]
        for kind,lab in [('N',0),('IR',1),('B',2),('OR',3)]:
            ok=0;okv=0
            for r in range(3):
                x=torch.tensor(sig(kind,rpm,SNR),dtype=torch.float32).view(1,1,-1)
                ok+= net(x).argmax().item()==lab; okv+= (v1 is not None) and v1(x).argmax().item()==lab
            row.append(f'{kind}:{ok}/3(v1 {okv}/3)')
        print(rpm,' '.join(row))
