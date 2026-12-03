import sys; sys.path.insert(0,'.')
import numpy as np, torch, importlib
mod=importlib.import_module(sys.argv[1]); net=mod.Net({'P':1,'rated_slip':0.042})
N=int(sys.argv[2]); fs=3200; t=np.arange(N)/fs
for sig in [0.1,0.3]:
  rng=np.random.default_rng(5)
  X=[]
  for _ in range(600):
    f=60+rng.uniform(-0.05,0.05)
    X.append(np.cos(2*np.pi*f*t+rng.uniform(0,6.28))+sig*rng.standard_normal(N))
  X=torch.tensor(np.array(X)[:,None],dtype=torch.float32)
  b=net.brb_logit(X,net.features(X)).numpy()
  print(sig,'FA',(b>0).mean().round(3),'median',np.median(b).round(2))
