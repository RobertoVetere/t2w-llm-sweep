# prototype: joint-slip hypotheses (same scale factor for all harmonics of one class)
import numpy as np, torch, sys, os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import iter1
from t2w_base import NPH, FGRID, fault_orders
d=np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'cases.npz')); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders(); nb=o['bpfo']/o['ftf']
SLIP=float(sys.argv[1]) if len(sys.argv)>1 else 0.05
EXPL=int(sys.argv[2]) if len(sys.argv)>2 else 1
def zspec(i):
    net=iter1.Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
        zs=net.norm(m); _,_,oc=net(x,True)
    return zs[0].numpy(), oc.item()
def zat(zs,f):  # max over +-1 Hz
    idx=np.where(np.abs(FGRID-f)<=1.0)[0]
    return zs[:,idx].max(1) if len(idx) else np.zeros(zs.shape[0])
C=np.zeros((4,4),int)
for i in range(20):
    zs,oc=zspec(i); fr=rpm[i]/60
    A=np.arange(-0.01,0.0101,0.005)
    S=np.arange(0,0.05+1e-9,0.005)
    best={'IR':-9,'B':-9,'OR':-9}; arg={}
    for a in A:
        for s in S:
            f=fr*(1+a)
            bpfi=(o['bpfi']+nb*o['ftf']*min(s,SLIP))
            zi=[zat(zs,bpfi*f),zat(zs,(bpfi-1)*f),zat(zs,(bpfi+1)*f)]
            ir=(zi[0]+0.5*zi[1]+0.5*zi[2])/2
            q=f*(1-s); qc=f*(1-min(s,SLIP))
            zo=[zat(zs,o['bpfo']*qc),zat(zs,2*o['bpfo']*qc)]
            orr=(zo[0]+zo[1])/2
            zb=[zat(zs,2*o['bsf']*q),zat(zs,o['bsf']*q),zat(zs,o['ftf']*qc)]
            if EXPL:
                zc=zat(zs,o['bpfi']*f)  # crude
            b=(np.maximum(zb[0],0)+0.5*np.maximum(zb[1],0)+np.maximum(zb[2],0))/2.5
            for c,v in [('IR',ir),('B',b),('OR',orr)]:
                if v.max()>best[c]: best[c]=v.max(); arg[c]=(a,s)
    out=np.array([3-3*oc,best['IR'],best['B'],best['OR']]); p=out.argmax(); C[y[i],p]+=1
    print(i,y[i],p,' '.join(f'{v:6.2f}' for v in out), {k:(round(v[0],3),round(v[1],3)) for k,v in arg.items()}, '' if p==y[i] else '<--')
print(C, np.mean(np.diag(C)/C.sum(1)))
