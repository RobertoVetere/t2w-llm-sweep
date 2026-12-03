import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp13/FA_opus_s301')
import iter1, t2w_base
fs=3200; t=np.arange(12800)/fs
def motor(f,s,P,se_db=None,brb_db=None):
    fr=f*(1-s)/P; X=[]
    for ph in range(3):
        th=-2*np.pi*ph/3; x=np.cos(2*np.pi*f*t+th)+10**(-50/20)*np.cos(2*np.pi*2*f*t+th)
        if se_db: a=10**(se_db/20); x+=a*np.cos(2*np.pi*(f+fr)*t+th)+a*np.cos(2*np.pi*(f-fr)*t+th)
        if brb_db: a=10**(brb_db/20); x+=a*np.cos(2*np.pi*(1-2*s)*f*t+th)+a*0.5*np.cos(2*np.pi*(1+2*s)*f*t+th)
        X.append(x+1e-4*np.random.randn(len(t)))
    return torch.tensor(np.array(X)[None],dtype=torch.float32)
np.random.seed(0)
for P,f,s in [(1,50,0.03),(1,50,0.005),(2,50,0.03),(1,33.3,0.04)]:
  m={'P':P,'rated_slip':0.04}
  for kw in ({},{'se_db':-40},{'brb_db':-40}):
    x=motor(f,s,P,**kw)
    print(P,f,s,kw,'iter1',iter1.Net(m)(x).numpy().round(2),'base',t2w_base.Net(m)(x).numpy().round(2),'A-only',iter1.Net(m)(x[:,:1]).numpy().round(2))
