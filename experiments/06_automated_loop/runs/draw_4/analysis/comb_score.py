# Compare comb-level variants (diagnostic only)
import numpy as np, torch, torch.nn as nn, math
from t2w_base import *
from iter1 import Net, clean_templates, templates, tol_hz
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders(); NBALL=round(o['bpfo']/o['ftf'])
def zspec(i):
  net=HandNet(int(r[i])); x=torch.tensor(X[i:i+1,None])
  with torch.no_grad():
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
    return net.norm(m)[0].numpy()
def comb_ks(fr):
  tpl=templates(); others=[m*fr for c in ('IR',) for m,w in tpl[c]]
  ks=[]
  for k in range(1,2*NBALL+1):
    if k%NBALL==0: continue
    f0=k*o['ftf']*fr
    if any(abs(f0-j*fr)<=tol_hz(f0)+tol_hz(j*fr) for j in range(1,7)): continue
    if any(abs(f0-f2)<=tol_hz(f0)+tol_hz(f2) for f2 in others): continue
    ks.append(k)
  return ks
print(comb_ks(1730/60), comb_ks(1797/60))
for i in range(20):
  zs=zspec(i); fr=r[i]/60
  def lz(f0): idx=np.where(np.abs(FGRID-f0)<=tol_hz(f0))[0]; return zs[:,idx].max(1)  # per band
  ks=comb_ks(fr)
  comb=np.mean([lz(k*o['ftf']*fr) for k in ks],0)   # per band
  orl=(lz(o['bpfo']*fr)+lz(2*o['bpfo']*fr))/2
  net=Net(int(r[i]))
  with torch.no_grad(): lo,sc=net(torch.tensor(X[i:i+1,None]),return_scores=True)
  print(i,y[i],'comb/band',' '.join(f'{v:4.2f}' for v in comb[:3]),'| OR-comb',' '.join(f'{v:5.2f}' for v in (orl-comb)[:3]),
        '| iter1 logits',' '.join(f'{v:5.2f}' for v in lo[0].tolist()))
