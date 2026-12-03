import sys, numpy as np, torch
sys.path.insert(0,'.')
import t2w_base, iter1
fs=3200
def sig(f,P,s,N,C,kind,noise_db=-65,h2=-20,seed=0):
    r=np.random.default_rng(seed); t=np.arange(N)/fs; fr=f*(1-s)/P
    comps=[(f,0.0)]
    if kind=='BRB': comps+= [(f*(1-2*s),-40),(f*(1+2*s),-46)]
    if kind=='SE': comps+= [(f-fr,-40),(f+fr,-40)]
    X=[]
    for c in range(C):
        ph=-2*np.pi*c/3
        x=sum(10**(a/20)*np.cos(2*np.pi*fq*t+ph*(1 if fq>0 else 1)) for fq,a in comps)
        x+=10**(h2/20)*np.cos(2*np.pi*2*f*t+2*ph*-1)  # 2nd harmonic: negative sequence
        x+=10**(-25/20)*np.cos(2*np.pi*5*f*t-5*ph)
        x+=r.standard_normal(N)*10**(noise_db/20)*np.sqrt(N/2)/np.sqrt(N)*10
        X.append(x)
    return np.array(X)
rows=[]
for f,P,rs in [(60,1,0.042),(50,2,0.03),(60,2,0.025),(30,2,0.03),(50,3,0.04)]:
  for N in [3200,6400,12800]:
    for C in [1,3]:
      for kind in ['H','BRB','SE']:
        s=rs*0.8
        x=torch.tensor(sig(f,P,s,N,C,kind)[None],dtype=torch.float32)
        m={'P':P,'rated_slip':rs}
        a=t2w_base.Net(m)(x)[0].numpy(); b=iter1.Net(m)(x)[0].numpy()
        print(f,P,N,C,kind,'base',a.argmax(),np.round(a,2),'iter1',b.argmax(),np.round(b,2), '' if a.argmax()==b.argmax() else '  <-- CHANGED')
