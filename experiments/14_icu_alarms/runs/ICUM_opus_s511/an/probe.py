import sys, numpy as np, torch, math
sys.path.insert(0,'/tmp/wsp14/ICUM_opus_s511')
mod = __import__(sys.argv[1] if len(sys.argv)>1 else 't2w_base')
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=mod.Net().eval()
with torch.no_grad(): out=net(X)
print(out, y)
# features
import t2w_base as tb
n=tb.Net()
with torch.no_grad():
  x=X; B,C,N=x.shape
  ecg=n._bandpass(x[:,0:2].reshape(B*2,1,N),n.lp_ecg).reshape(B,2,N)
  pul=n._bandpass(x[:,2:4].reshape(B*2,1,N),n.lp_pulse).reshape(B,2,N)
  filt=torch.cat([ecg,pul],1)
  fw=filt.flip(-1).unfold(-1,750,125).flip(-1)
  q=torch.quantile(fw,torch.tensor([.05,.95]),dim=-1); amp=q[1]-q[0]; ratio=amp/amp.median(-1,keepdim=True).values
  fwd=fw[:,:,:9]
  r=n._acf(fwd); rf,lf=n._peak_max(r,50,150); rs,ls=n._peak_max(r,150,375)
  e=fwd[:,0:2]; e=e-e.mean(-1,keepdim=True); dd=e[...,1:]-e[...,:-1]
  fm=torch.sqrt((dd**2).mean(-1)/((e**2).mean(-1)+1e-12))*250/(2*math.pi)
  np.set_printoptions(precision=2,suppress=True,linewidth=200)
  for b in range(B):
    print('case',b,'y',y[b])
    for c in range(4):
      print(' ch',c,'rf',rf[b,c].numpy(),'\n      lagf',lf[b,c].numpy(),'\n      rs',rs[b,c].numpy(),'\n      ratio',ratio[b,c,:9].numpy())
      if c<2: print('      fm',fm[b,c].numpy())
