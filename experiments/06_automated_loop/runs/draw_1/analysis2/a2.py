import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import fault_orders
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders(); print({k:round(v,3) for k,v in o.items()})
names=['N','IR','B','OR']
for i in [int(a) for a in sys.argv[1:]]:
    net=Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x-x.mean()))))[0].numpy()
    fr=rpm[i]/60
    for k in range(5):
        env=e[k]-e[k].mean(); L=len(env)
        sp=np.abs(np.fft.rfft(env*np.hanning(L),n=L*8)); f=np.fft.rfftfreq(L*8,1/1500)
        m=(f>5)&(f<600); mu,sd=sp[m].mean(),sp[m].std(); zz=(sp-mu)/sd
        pk=[j for j in range(1,len(sp)-1) if m[j] and zz[j]>3 and sp[j]>=sp[j-1] and sp[j]>=sp[j+1]]
        pk=sorted(pk,key=lambda j:-zz[j])[:8]
        print(i,names[y[i]],'band',k,' '.join(f'{f[j]/fr:.2f}x({zz[j]:.1f})' for j in pk))
