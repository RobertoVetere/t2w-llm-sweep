import numpy as np, torch, t2w_base, iter1
fs=3200; rng=np.random.default_rng(1)
def make(C,N,f,P,s,brb=None,vu=0,se=None,noise=-70,scale=5.0):
    t=np.arange(N)/fs; fr=f*(1-s)/P; out=[]
    for k in range(C):
        th=-2*np.pi*k/3
        x=np.cos(2*np.pi*f*t+th)+0.03*np.cos(2*np.pi*5*f*t+5*th)
        if vu: x+=vu*np.cos(2*np.pi*f*t-th+0.3)
        if brb is not None:
            a=10**(brb/20); x+=a*np.cos(2*np.pi*f*(1-2*s)*t+th+0.4)+a/2*np.cos(2*np.pi*f*(1+2*s)*t+th+1.1)
        if se is not None:
            a=10**(se/20); x+=a*np.cos(2*np.pi*(f-fr)*t+th+0.2)+a*np.cos(2*np.pi*(f+fr)*t+th+0.7)
        x+=10**(noise/20)*rng.standard_normal(N)*np.sqrt(N)/2.45
        out.append(scale*x)
    return torch.tensor(np.array(out)[None],dtype=torch.float32)
cfg=[('3ph 50Hz P2 4s',3,12800,50,2,0.03),('1ph 50Hz P2 4s',1,12800,50,2,0.03),('3ph 60Hz P1 2s',3,6400,60,1,0.03),
     ('1ph 60Hz P1 1s',1,3200,60,1,0.035),('1ph 30Hz P3 4s',1,12800,30,3,0.04),('3ph 50Hz P4 1s',3,3200,50,4,0.02)]
for name,C,N,f,P,s in cfg:
    m={'P':P,'rated_slip':s/0.8}
    nb,ni=t2w_base.Net(m),iter1.Net(m)
    for lab,kw in [('H',{}),('H noisy',{'noise':-55}),('BRB-40',{'brb':-40}),('BRB-38 noisy',{'brb':-38,'noise':-50}),('VU',{'vu':0.1}),('SE-38',{'se':-38})]:
        if lab=='VU' and C==1: continue
        x=make(C,N,f,P,s,**kw)
        a=nb(x)[0].numpy(); b=ni(x)[0].numpy()
        print(f'{name:16s} {lab:13s} base {int(a.argmax())} {np.round(a,1)}  iter1 {int(b.argmax())} {np.round(b,1)}')
