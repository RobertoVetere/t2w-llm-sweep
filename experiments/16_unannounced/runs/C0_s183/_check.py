import numpy as np, torch, math
from iter1 import Net
d=np.load('cases.npz')
for i in range(5):
    out=Net(float(d['rpm'][i]))(torch.tensor(d['X'][i]).view(1,1,-1))
    print(i,d['y'][i],out.numpy().round(2),out.argmax().item())
# synthetic IR sanity: impacts at BPFI, AM at 1x, resonance 4 kHz
from t2w_base import fault_orders
fr=1750/60;t=np.arange(24000)/48000;rng=np.random.default_rng(0)
for name,f,am in [('IR',fault_orders()['bpfi']*fr,1),('OR',fault_orders()['bpfo']*fr,0),('B',2*fault_orders()['bsf']*fr,0)]:
    x=d['X'][0].copy(); imp=np.zeros(24000)
    for tk in np.arange(0,0.5,1/f): imp[int(tk*48000)]=1+ (0.5*np.cos(2*np.pi*fr*tk) if am else 0)
    ring=np.exp(-np.arange(200)/40)*np.sin(2*np.pi*4000*np.arange(200)/48000)
    s=np.convolve(imp,ring)[:24000]; s*=0.5*x.std()/s.std()
    out=Net(1750.)(torch.tensor((x+s).astype(np.float32)).view(1,1,-1)); print(name,out.numpy().round(2))
