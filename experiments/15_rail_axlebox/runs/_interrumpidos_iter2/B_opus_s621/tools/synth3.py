import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s621')
import numpy as np, torch, importlib, t2w_base as t
mod=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('/tmp/wsp15/B_opus_s621/cases.npz'); rng=np.random.default_rng(1)
fs=48000; n=192000
def train(rate, mod_=None, amp=0.01, fres=8000, slip=0.01):
    x=np.zeros(n); per=1/(rate*(1-slip)); tk=rng.uniform(0,per)
    ring=np.exp(-np.arange(400)/60)*np.sin(2*np.pi*fres*np.arange(400)/fs)
    while tk<n/fs-0.01:
        i=int(tk*fs); a=amp*(mod_(tk) if mod_ else 1); x[i:i+400]+=a*ring; tk+=per*(1+0.01*rng.standard_normal())
    return x
geoms={'axle':(15,0.17944,1.0,np.radians(12.3)),'6205':(9,0.3126,1.537,0.0),'NU':(14,0.16,1.0,0.0)}
for gname,g in geoms.items():
    t.NB,t.DBALL,t.DPITCH,t.ANG=g; o=t.fault_orders()
    for rpm in [200,500,2000]:
        fr=rpm/60
        for name,rate,m in [('OR',o['bpfo']*fr,None),('IR',o['bpfi']*fr,lambda s:0.6+0.4*np.cos(2*np.pi*fr*s)),
                              ('B',2*o['bsf']*fr,lambda s:np.maximum(np.cos(2*np.pi*o['ftf']*fr*s),0)),('N',1,lambda s:0)]:
            res=[]
            for amp in [0.015,0.03]:
              for base in [1,3]:
                for fres in [2000,8000]:
                    x=d['X'][base,0]+train(rate,m,amp=amp,fres=fres)
                    out=mod.Net(rpm)(torch.tensor(x[None,None],dtype=torch.float32))
                    res.append(mod.CLASSES[out.argmax(1).item()][0]+'%.1f'%(out[0,1:].max()-out[0,0]).item())
            print(gname,rpm,name,' '.join(res))
