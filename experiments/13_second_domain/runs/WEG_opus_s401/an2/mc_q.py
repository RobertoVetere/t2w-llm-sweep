import sys; sys.path.insert(0,'.')
import numpy as np, torch, iter1
net=iter1.Net({'P':1,'rated_slip':0.042})
for N in [3200,12800]:
  fs=3200; t=np.arange(N)/fs; rng=np.random.default_rng(11)
  X=[np.cos(2*np.pi*(60+rng.uniform(-.05,.05))*t+rng.uniform(0,6.28))+0.3*rng.standard_normal(N) for _ in range(1500)]
  X=torch.tensor(np.array(X)[:,None],dtype=torch.float32)
  b=net.brb_logit(X,net.features(X)).numpy()*6
  T=N/fs; M=3*(7.56-2.5)*T; g=net.pair_gate_db(0.05/M)
  e=b+g  # s - fl
  print(N,'gate',round(g,2),'empirical 95%',np.percentile(e,95).round(2),'FA',(b>0).mean())
