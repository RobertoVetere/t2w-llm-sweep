import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp13/FA_opus_s301')
import iter1, t2w_base
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=iter1.Net({'P':1,'rated_slip':0.04})
for C in (3,1):
  for n in (12800,6400,3200):
    out=net(X[:,:C,:n]); print(C,n,out.argmax(1).tolist()); print(out.numpy().round(2))
# regression: other P on same signals and base comparison for P=2
for P in (2,3):
  a=iter1.Net({'P':P,'rated_slip':0.04})(X); b=t2w_base.Net({'P':P,'rated_slip':0.04})(X)
  print(P,(a-b).abs().max().item())
