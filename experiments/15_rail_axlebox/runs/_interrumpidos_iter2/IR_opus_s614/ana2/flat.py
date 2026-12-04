# wheel-flat / out-of-round stress test: once-per-rev impacts added to REAL healthy windows
import numpy as np,torch,sys,math,importlib
sys.path.insert(0,'.')
mod=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('cases.npz');X=d['X'].astype(np.float64);rpm=500
rng=np.random.default_rng(1)
FS=48000;N=192000
def flat(x,snr,fr,jit=0.002,fres=5000,dec=60):
    imp=np.zeros(N);tt=rng.uniform(0,1/fr)
    while tt<N/FS:
        imp[int(tt*FS)]+=1; tt+=1/fr*(1+rng.normal(0,jit))
    h=np.exp(-np.arange(600)/dec)*np.sin(2*np.pi*fres*np.arange(600)/FS)
    s=np.convolve(imp,h)[:N]; s*=snr*x.std()/s.std(); return x+s
n=mod.Net(rpm)
for snr in [0.1,0.3,1.0,3.0]:
  for fres in [3000,8000]:
    Y=np.stack([flat(X[i,0],snr,rpm/60,fres=fres) for i in range(1,6)])[:,None].astype(np.float32)
    with torch.no_grad(): out=n(torch.tensor(Y))
    print(snr,fres,''.join('NIBO'[q] for q in out.argmax(1).tolist()),np.round(out[:,1:].numpy(),1).tolist())
