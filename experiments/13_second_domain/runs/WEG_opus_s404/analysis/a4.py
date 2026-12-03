import sys; sys.path.insert(0,'/tmp/wsp13/WEG_opus_s404')
import numpy as np, torch, math
import t2w_base as tb, iter1 as it
d=np.load('/tmp/wsp13/WEG_opus_s404/cases.npz'); X=torch.tensor(d['X']); y=d['y']
m={'P':1,'rated_slip':0.042}
print(tb.Net(m)(X)); out=it.Net(m)(X); print(out); print('pred',out.argmax(1).tolist(),'true',y.tolist())
# synthetic regression
rng=np.random.default_rng(0); FS=3200
def sig(f,P,s,N,C,brb=0,se=0,vu=0,h2=0.1):
    t=np.arange(N)/FS; fr=f*(1-s)/P; out=[]
    for ph in range(C):
        a=-2*np.pi*ph/3; amp=1+(vu if ph==0 else 0)
        x=amp*np.cos(2*np.pi*f*t+a)+h2*np.cos(4*np.pi*f*t+2*a)
        x+=brb*(np.cos(2*np.pi*(1-2*s)*f*t+a)+0.5*np.cos(2*np.pi*(1+2*s)*f*t+a))
        x+=se*(np.cos(2*np.pi*(f-fr)*t+a)+np.cos(2*np.pi*(f+fr)*t+a))
        x+=1e-3*rng.standard_normal(N); out.append(x)
    return torch.tensor(np.array(out)[None],dtype=torch.float32)
for (f,P,s,N,C) in [(50,2,0.03,12800,3),(60,1,0.04,12800,1),(60,1,0.04,3200,1),(25,3,0.02,6400,3),(50,4,0.03,12800,1)]:
    mm={'P':P,'rated_slip':s*1.0}
    for name,kw in [('H',{}),('BRB',{'brb':0.02}),('SE',{'se':0.02}),('VU',{'vu':0.1})]:
        x=sig(f,P,s*0.8,N,C,**kw)
        a=tb.Net(mm)(x)[0].numpy().round(2); b=it.Net(mm)(x)[0].numpy().round(2)
        print(f,P,N,C,name,a,b)
