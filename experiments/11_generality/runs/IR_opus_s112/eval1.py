import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        o=Net(float(rpm[i]))(x)[0]; o1=HandNet(float(rpm[i]))(x)[0]
    print(i,y[i],o.argmax().item(),np.round(o.numpy(),2),' v1 B/OR',np.round(o1[2:].numpy(),2))
# synthetic sanity: pure OR-like and B-like impulse trains through new net vs v1 (B/OR logits must equal)
from t2w_base import fault_orders
fo=fault_orders(); fs=48000; t=np.arange(24000)/fs; rng=np.random.default_rng(0)
for name,f in [('OR',fo['bpfo']),('B',2*fo['bsf'])]:
    fr=1750/60; s=np.zeros(24000); ti=np.arange(0,0.5,1/(f*fr))
    for t0 in ti:
        k=int(t0*fs); n=np.arange(24000-k); s[k:]+=np.exp(-n/fs*800)*np.sin(2*np.pi*3500*n/fs)
    s+=0.3*rng.standard_normal(24000)
    x=torch.tensor(s[None,None],dtype=torch.float32)
    with torch.no_grad(): print(name,np.round(Net(1750)(x)[0].numpy(),2),np.round(HandNet(1750)(x)[0].numpy(),2))
