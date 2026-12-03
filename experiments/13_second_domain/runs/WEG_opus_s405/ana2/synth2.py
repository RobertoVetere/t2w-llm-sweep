import numpy as np,torch,sys
sys.path.insert(0,'.')
import t2w_base, iter1, iter2
FS=3200; rng=np.random.default_rng(0)
def gen(f=50,P=2,s=0.03,N=12800,C=3,brb=0,ur=0.4,vu=0,se=0,noise=-60,h2=0,seq=1,scale=1.0,mod=0):
    t=np.arange(N)/FS; fr=f*(1-s)/P; out=[]
    for k in range(3):
        ph=-seq*2*np.pi*k/3
        x=np.cos(2*np.pi*f*t+ph)
        if vu: x+=vu*np.cos(2*np.pi*f*t-ph+0.3)
        if brb: x+=brb*np.cos(2*np.pi*f*(1-2*s)*t+ph+0.5)+ur*brb*np.cos(2*np.pi*f*(1+2*s)*t+ph+1.0)
        if se: x+=se*(np.cos(2*np.pi*(f-fr)*t+ph)+np.cos(2*np.pi*(f+fr)*t+ph))
        if h2: x+=h2*np.cos(2*np.pi*2*f*t+2*ph)
        if mod: x*= (1+mod*np.cos(2*np.pi*7.3*t))
        x+=10**(noise/20)*rng.standard_normal(N)
        out.append(x*scale)
    X=np.array(out)[:C]
    return torch.tensor(X[None],dtype=torch.float32)
db=lambda v:10**(v/20)
tests=[('healthy 3ph 50Hz 4s',dict()),('brb -40 3ph',dict(brb=db(-40))),('brb -40 1ph',dict(brb=db(-40),C=1)),
('brb -40 1ph 1s 60Hz P1',dict(brb=db(-40),C=1,N=3200,f=60,P=1,s=0.02)),('healthy 1ph 1s 60Hz P1 h2',dict(C=1,N=3200,f=60,P=1,s=0.02,h2=db(-18))),
('vu 3%',dict(vu=0.03)),('se -38',dict(se=db(-38))),('se -38 1ph',dict(se=db(-38),C=1)),('healthy noise -45',dict(noise=-45)),
('sym mod 7.3Hz -38',dict(mod=2*db(-38))),('brb neg seq',dict(brb=db(-40),seq=-1)),('healthy 60Hz P3 2s',dict(f=60,P=3,N=6400)),
('brb -42 15Hz inverter P2 4s',dict(f=15,brb=db(-42),s=0.1)),('se P1 3ph 4s',dict(P=1,se=db(-38),s=0.03)),('brb scale1e3',dict(brb=db(-40),scale=1e3)),('brb -40 U/L .8',dict(brb=db(-40),ur=0.8)),('brb -40 U/L 1',dict(brb=db(-40),ur=1.0)),('brb -38 U/L .9 1ph 1s P1',dict(brb=db(-38),ur=0.9,C=1,N=3200,f=60,P=1,s=0.03)),('brb -44 U/L .7 4s',dict(brb=db(-44),ur=0.7)),('sym mod 7.3 -38 noise -45',dict(mod=2*db(-38),noise=-45)),('brb -40 U/L1 noise -45',dict(brb=db(-40),ur=1.0,noise=-45))]
for name,kw in tests:
    P=kw.get('P',2); m={'P':P,'rated_slip':0.042}
    x=gen(**kw)
    a=t2w_base.Net(m)(x)[0].numpy(); b=iter1.Net(m)(x)[0].numpy(); c=iter2.Net(m)(x)[0].numpy()
    print('%-28s base %5.2f->%d | it1 %5.2f->%d | it2 %5.2f->%d'%(name,a[1],a.argmax(),b[1],b.argmax(),c[1],c.argmax()))
