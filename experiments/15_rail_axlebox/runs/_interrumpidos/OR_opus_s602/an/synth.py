import numpy as np, torch, math, t2w_base as T, importlib
import iter1
rng=np.random.default_rng(0)
def sig(kind,rpm,snr=0.5):
  fs=48000; n=192000; t=np.arange(n)/fs; fr=rpm/60; o=T.fault_orders()
  x=rng.normal(0,1,n)
  # track impacts (healthy disturbance)
  for k in rng.integers(0,n-2000,6): x[k:k+2000]+=20*np.exp(-np.arange(2000)/200)*np.sin(2*np.pi*1500*np.arange(2000)/fs)
  if kind=='N': return x
  f={'IR':o['bpfi'],'OR':o['bpfo'],'B':o['bsf']*2}[kind]*fr*0.99
  times=np.arange(0,4,1/f)+rng.normal(0,0.002/f*50,len(np.arange(0,4,1/f)))*0
  imp=np.zeros(n)
  for tt in times:
    i=int(tt*fs)
    if i<n:
      a=1.0
      if kind=='IR': a=0.5*(1+np.cos(2*np.pi*fr*tt))
      if kind=='B': a=0.5*(1+np.cos(2*np.pi*o['ftf']*fr*tt))
      imp[i]+=a
  h=np.exp(-np.arange(400)/60)*np.sin(2*np.pi*3500*np.arange(400)/fs)
  return x+snr*8*np.convolve(imp,h)[:n]
for geo in [(15,0.17944,1.0,math.radians(12.3)),(9,0.3126,1.537,0.)]:
  T.NB,T.DBALL,T.DPITCH,T.ANG=geo
  for rpm in (200,500,1000,2000):
    net=iter1.Net(rpm)
    for kind in ['N','IR','B','OR']:
      X=torch.tensor(np.stack([sig(kind,rpm)[None] for _ in range(2)]),dtype=torch.float32)
      out,sc=net(X,return_scores=True)
      print(geo[0],rpm,kind,[iter1.CLASSES[i] for i in out.argmax(1)], np.round(sc.numpy(),1).tolist())
