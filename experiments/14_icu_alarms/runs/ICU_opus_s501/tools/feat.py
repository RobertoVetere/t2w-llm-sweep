import sys, numpy as np, torch, math
sys.path.insert(0,'/tmp/wsp14/ICU_opus_s501')
import t2w_base as m
import torch.nn.functional as F
src=open('/tmp/wsp14/ICU_opus_s501/t2w_base.py').read()
# instrument: exec forward body with prints
d=np.load('/tmp/wsp14/ICU_opus_s501/cases.npz'); X=torch.tensor(d['X'])
net=m.Net()
self=net; _sig=m._sig
x=X; fs=250.
B,C,N=x.shape
avail=(x.abs().amax(-1)>0).float()
ecg=self._bandpass(x[:,0:2].reshape(B*2,1,N),self.lp_ecg).reshape(B,2,N)
pul=self._bandpass(x[:,2:4].reshape(B*2,1,N),self.lp_pulse).reshape(B,2,N)
filt=torch.cat([ecg,pul],1)
W,S=self.win,self.step
fw=filt.flip(-1).unfold(-1,W,S).flip(-1); rw=x.flip(-1).unfold(-1,W,S).flip(-1)
K=fw.shape[2]; Kd=min(K,self.n_decision)
q=torch.quantile(fw,torch.tensor([0.05,0.95]),dim=-1); amp=q[1]-q[0]; ref=amp.median(-1,keepdim=True).values; ratio=amp/(ref+1e-9)
fwd=fw[:,:,:Kd]; r=self._acf(fwd)
r_fast,lag_fast=self._peak_max(r,*self.lag_fast); r_slow,lag_slow=self._peak_max(r,*self.lag_slow)
e=fwd[:,0:2]; e=e-e.mean(-1,keepdim=True); dd=e[...,1:]-e[...,:-1]
fm=torch.sqrt((dd**2).mean(-1)/((e**2).mean(-1)+1e-12))*fs/(2*math.pi)
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for i in range(6):
  print('=== case',i,'y',d['y'][i],'avail',avail[i].numpy())
  for c in range(4):
    print(' ch',c,'rfast',r_fast[i,c].numpy(),'\n      lagf',(60*fs/lag_fast[i,c]).numpy().round(0),'\n      rslow',r_slow[i,c].numpy(),'\n      ratio',ratio[i,c,:Kd].numpy())
  print(' fm0',fm[i,0].numpy(),'\n fm1',fm[i,1].numpy())
