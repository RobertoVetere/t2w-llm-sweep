# Surrogate (phase-randomised, same PSD) reference vs white-noise reference
import numpy as np, torch
from iter1 import Net
from t2w_base import WIN, FS
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
g=torch.Generator().manual_seed(7)
NS=4
phi=torch.rand(NS,WIN//2+1,generator=g)*2*np.pi; phi[:,0]=0; phi[:,-1]=0
def surr(x):
    Xf=torch.fft.rfft(x,dim=-1)                      # (B,1,F)
    S=torch.fft.irfft(Xf.abs().unsqueeze(1)*torch.exp(1j*phi)[None,:,None,:],n=WIN,dim=-1) # B,NS,1,N
    return S.reshape(-1,1,WIN)
def stats(n,x):
    with torch.no_grad():
        mi,me=n._mod_index(x)
        ms,_=n._mod_index(surr(x)); ms=ms.view(x.shape[0],NS,-1).mean(1)
    return mi/n.ref, mi/ms, me/me.max(1,keepdim=True).values
for i in range(8):
    n=Net(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    a,b,v=stats(n,x)
    print(i,y[i],'white',a.numpy().round(2),'surr',b.numpy().round(2),'valid',(v>=0.1).numpy().astype(int))
# null: gaussian & coloured gaussian (narrow resonance) healthy
from scipy.signal import lfilter, iirpeak
n=Net(1750.)
rng=np.random.default_rng(11)
for f0,Q in [(None,None),(3300,30),(2000,50),(4500,15)]:
    xs=[]
    for k in range(40):
        w=rng.standard_normal(WIN+2000)
        if f0: b_,a_=iirpeak(f0,Q,FS); w=lfilter(b_,a_,w)+0.05*w
        xs.append(w[2000:])
    x=torch.tensor(np.array(xs)[:,None],dtype=torch.float32)
    a,b,v=stats(n,x)
    va=v>=0.1
    sa=torch.where(va,a,0*a).max(1).values; sb=torch.where(va,b,0*b).max(1).values
    print('null',f0,Q,'white-ref s mean %.2f max %.2f | surr-ref s mean %.2f std %.3f max %.2f'%(sa.mean(),sa.max(),sb.mean(),sb.std(),sb.max()))
