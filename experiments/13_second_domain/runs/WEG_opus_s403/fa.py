import numpy as np, torch, importlib
FS=3200; rng=np.random.default_rng(1)
nets={m:importlib.import_module(m) for m in ['t2w_base','iter1']}
for f,P,N,C in [(60,1,3200,1),(50,2,3200,1),(50,2,12800,3),(60,3,6400,1),(50,1,12800,3)]:
  t=np.arange(N)/FS; s=0.04; cnt={m:np.zeros(4,int) for m in nets}
  for r in range(40):
    X=[]
    for ph in range(C):
      th=-2*np.pi*ph/3
      X.append(np.cos(2*np.pi*f*t+th)+0.1*np.cos(2*np.pi*2*f*t+2*th)+0.02*rng.standard_normal(N))
    x=torch.tensor(np.array(X)[None],dtype=torch.float32)
    for m,mod in nets.items(): cnt[m][int(mod.Net({'P':P,'rated_slip':0.042})(x).argmax())]+=1
  print(f,P,N,C,{m:c.tolist() for m,c in cnt.items()})
