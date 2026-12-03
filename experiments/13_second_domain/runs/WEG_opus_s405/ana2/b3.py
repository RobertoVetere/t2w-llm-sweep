import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net({'P':1,'rated_slip':0.042}); F=n.features(X)
FS=3200
for i in range(6):
    f=float(F['f0'][i]); x=X[i,0].double().numpy(); x=x-x.mean(); N=len(x)
    w=np.kaiser(N,9.49); nf=1<<17; S=np.abs(np.fft.rfft(x*w,nf)); fr=np.fft.rfftfreq(nf,1/FS)
    A1=S[int(round(f/(FS/nf)))]
    line='case %d y%d load%d '%(i,d['y'][i],d['load'][i])
    for h in (1,2,3,5,7):
        idx=lambda q:int(round(q/(FS/nf)))
        H=20*np.log10(S[idx(h*f)]/A1)
        Lb=max(20*np.log10(S[idx(h*f-o)]/A1) for o in np.arange(4,8,0.125))
        Ub=max(20*np.log10(S[idx(h*f+o)]/A1) for o in np.arange(4,8,0.125))
        line+='| h%d %5.1f L%5.1f U%5.1f '%(h,H,Lb,Ub)
    print(line)
