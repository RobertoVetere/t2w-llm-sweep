import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s603')
import iter1
d=np.load('/tmp/wsp15/OR_opus_s603/cases.npz')
for i in range(6):
    n=iter1.Net(float(d['rpm'][i]))
    out=n(torch.tensor(d['X'][i:i+1]))
    print(i,d['y'][i],out.numpy().round(2),out.argmax(1).item())
# sanity at other speeds/geometries: synthetic noise + periodic impacts
fs=48000; t=np.arange(192000)/fs
from t2w_base import fault_orders
o=fault_orders(); rng=np.random.default_rng(0)
for rpm in [200,800,2000]:
    for cls,key in [(0,None),(1,'bpfi'),(2,'bsf2'),(3,'bpfo')]:
        x=rng.normal(0,1,len(t))
        if key:
            f=(2*o['bsf'] if key=='bsf2' else o[key])*rpm/60
            imp=np.zeros(len(t)); tk=np.arange(0,4,1/f); imp[(tk*fs).astype(int)]=1
            if key=='bpfi': imp*=np.interp(np.arange(len(t)),np.arange(len(t)),1+0.8*np.cos(2*np.pi*rpm/60*t))
            ring=np.exp(-np.arange(200)/40)*np.sin(2*np.pi*2500*np.arange(200)/fs)
            x+=3*np.convolve(imp,ring)[:len(t)]
        out=iter1.Net(rpm)(torch.tensor(x[None,None],dtype=torch.float32))
        print(rpm,cls,out.numpy().round(2),out.argmax(1).item())
