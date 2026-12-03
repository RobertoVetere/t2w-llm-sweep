import sys; sys.path.insert(0,'.')
import numpy as np, torch, iter1
net=iter1.Net({'P':1,'rated_slip':0.042})
N=12800; fs=3200; t=np.arange(N)/fs; rng=np.random.default_rng(12); es=[]
T=N/fs; M=3*(7.56-2.5)*T; g=net.pair_gate_db(0.05/M)
for k in range(15):
  X=[np.cos(2*np.pi*(60+rng.uniform(-.05,.05))*t+rng.uniform(0,6.28))+0.3*rng.standard_normal(N) for _ in range(100)]
  X=torch.tensor(np.array(X)[:,None],dtype=torch.float32)
  es+=list(net.brb_logit(X,net.features(X)).numpy()*6+g)
es=np.array(es); print('gate',round(g,2),'emp95',np.percentile(es,95).round(2),'FA',(es>g).mean())
