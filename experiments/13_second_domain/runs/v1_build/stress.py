import numpy as np, torch, synth_test as st
from current_v1 import Net
rng=np.random.default_rng(5); st.rng=rng
def trial(c,C=3,noise=-70,rev=False,verbose=False):
    P=int(rng.integers(1,5)); f=float(rng.uniform(15,60)); rs=rng.uniform(0.015,0.05)
    s=rs*float(rng.choice([50.,60.]))*rng.uniform(0.6,1.3)/f; N=int(rng.integers(3200,12801))
    x=st.make(c,f,P,s,N,10**rng.uniform(-3,3),noise_db=noise,C=C)
    if rev and C==3: x=x[[0,2,1]]
    lg=Net({"P":P,"rated_slip":rs})(torch.tensor(x[None],dtype=torch.float32))
    ok=int(lg.argmax())==st.CLS.index(c)
    if verbose and not ok: print(c,f"P={P} f={f:.1f} 2sf={2*s*f:.2f} res={3.68*3200/N:.2f} fr={f*(1-s)/P:.2f}",lg.numpy().round(2))
    return ok
for name,kw in [("base",{}),("noise-50",{"noise":-50}),("rev",{"rev":True})]:
    print(name,{c:sum(trial(c,**kw) for _ in range(60)) for c in st.CLS}, "/60")
print("misses BRB:"); [trial("BRB",verbose=True) for _ in range(60)]
# batch + scale invariance
x=st.make("BRB",50,2,0.03,8000,1.0); xb=torch.tensor(np.stack([x,x*1e4]),dtype=torch.float32)
print(Net({"P":2,"rated_slip":0.03})(xb))
