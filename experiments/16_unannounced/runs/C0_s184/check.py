import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz')
for xi,yi,r in zip(d['X'],d['y'],d['rpm']):
    out=iter1.Net(float(r))(torch.tensor(xi).view(1,1,-1))[0]
    print(yi, r, out.numpy().round(2), int(out.argmax()))
# synthetic sanity: healthy case + periodic impacts at BPFI, AM at 1x, resonance 4 kHz
x=d['X'][0].astype(np.float64); r=float(d['rpm'][0]); fr=r/60; t=np.arange(24000)/48000
for name,f,am in [('IR',tb.fault_orders()['bpfi']*fr,1),('OR',tb.fault_orders()['bpfo']*fr,0),('B',2*tb.fault_orders()['bsf']*fr,0)]:
    imp=np.zeros(24000); k=np.arange(0,0.5,1/f); idx=(k*48000).astype(int); imp[idx]=1
    if am: imp*= (1+0.5*np.cos(2*np.pi*fr*t))
    ring=np.exp(-np.arange(200)/40)*np.sin(2*np.pi*4000*np.arange(200)/48000)
    s=np.convolve(imp,ring)[:24000]*0.5*x.std()/0.1
    out=iter1.Net(r)(torch.tensor(x+s,dtype=torch.float32).view(1,1,-1))[0]
    print('synthetic',name,out.numpy().round(2))
