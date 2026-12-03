import numpy as np, torch, importlib
FS=3200
def sig(f,P,s,N,C,kind,rng,ux=0.5):
    t=np.arange(N)/FS; fr=f*(1-s)/P; X=[]
    for ph in range(C):
        th=-2*np.pi*ph/3
        x=np.cos(2*np.pi*f*t+th)+0.1*np.cos(2*np.pi*2*f*t+2*th)+0.04*np.cos(2*np.pi*3*f*t)
        if kind in('BRB','BRBJ'):
            x+=0.015*np.cos(2*np.pi*f*(1-2*s)*t+th)+(0.0005 if kind=='BRBJ' else 0.008)*np.cos(2*np.pi*f*(1+2*s)*t+th)
        if kind=='SE': x+=0.012*np.cos(2*np.pi*(f-fr)*t+th)+0.012*np.cos(2*np.pi*(f+fr)*t+th)+0.003*np.cos(2*np.pi*abs(f-2*fr)*t+th)
        if kind=='VU': x+=0.12*np.cos(2*np.pi*f*t-th+0.3)
        x+=0.003*rng.standard_normal(N)
        X.append(x)
    return np.array(X)*7.3
rng=np.random.default_rng(0)
nets={m:importlib.import_module(m) for m in ['iter1','iter2']}
names=['H','BRB','VU','SE']; res={m:0 for m in nets}; tot=0
for f in [50,60,30]:
  for P in [1,2,3]:
    for N in [3200,12800]:
      for C in [1,3]:
        for kind in ['H','BRB','BRBJ','VU','SE']:
          if kind=='VU' and C==1: continue
          s=0.03*(50/f if f<50 else 1)
          x=torch.tensor(sig(f,P,s,N,C,kind,rng)[None],dtype=torch.float32)
          true='BRB' if kind=='BRBJ' else kind; pr={}
          for m,mod in nets.items():
            o=mod.Net({'P':P,'rated_slip':0.03})(x); pr[m]=names[int(o.argmax())]; res[m]+=pr[m]==true
          tot+=1
          if pr['iter1']!=pr['iter2'] or pr['iter2']!=true: print(f,P,N,C,kind,pr)
print(res,tot)
