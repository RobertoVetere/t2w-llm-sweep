import numpy as np, torch, iter1, t2w_base as T
d=np.load('cases.npz'); X=d['X']; rng=np.random.default_rng(0)
o=T.fault_orders(); fs=48000; t=np.arange(192000)/fs
def imp(rate, fr, mod, amp):
  s=np.zeros_like(t); tk=0.0
  while tk<4:
    j=int(tk*fs); a=amp*(1+mod*np.cos(2*np.pi*fr*tk))
    n=min(400,192000-j); s[j:j+n]+=a*np.exp(-np.arange(n)/fs*1500)*np.sin(2*np.pi*5000*np.arange(n)/fs)
    tk+=1/rate*(1+0.01*rng.standard_normal())
  return s
for rpm in [200,500,1200,2000]:
  fr=rpm/60; net=iter1.Net(rpm)
  for name,rate,mod in [('IR',o['bpfi']*fr,0.8),('B',2*o['bsf']*fr,0.5),('OR',o['bpfo']*fr,0)]:
    x=X[1,0]+imp(rate,fr,mod,0.01)
    lo=net(torch.tensor(x[None,None],dtype=torch.float32))[0].detach().numpy()
    print(rpm,name,lo.round(2),T.CLASSES[lo.argmax()])
print('debug')
rpm=500; fr=rpm/60; net=iter1.Net(rpm)
x=X[1,0]+imp(o['bpfo']*fr,fr,0,0.01)
print(np.abs(imp(o['bpfo']*fr,fr,0,0.01)).max(), np.abs(imp(o['bpfi']*fr,fr,0.8,0.01)).max())
