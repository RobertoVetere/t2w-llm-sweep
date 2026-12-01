import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import fault_orders, BANDS, FGRID
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders()
names=['N','IR','B','OR']
for i in range(20):
    net=Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        xx=x-x.mean()
        e=net.pool(net.absum(torch.relu(net.fb(xx))))[0].numpy()
    fr=rpm[i]/60
    out=[]
    for k in range(5):
        env=e[k]-e[k].mean(); L=len(env)
        sp=np.abs(np.fft.rfft(env*np.hanning(L),n=L*8)); f=np.fft.rfftfreq(L*8,1/1500)
        m=(f>5)&(f<600); mu,sd=sp[m].mean(),sp[m].std()
        def z(f0):
            t=0.01*f0+1; s=(np.abs(f-f0)<=t); return (sp[s].max()-mu)/sd
        out.append([z(o['bpfo']*fr),z(2*o['bpfo']*fr),z(3*o['bpfo']*fr),z(o['bpfo']*fr-o['ftf']*fr),z(o['bpfo']*fr+o['ftf']*fr),z(o['bpfo']*fr-fr),z(o['bpfo']*fr+fr),z(o['ftf']*fr),z(2*o['ftf']*fr),z(o['bsf']*fr),z(2*o['bsf']*fr), z(2*o['bsf']*fr-o['ftf']*fr),z(2*o['bsf']*fr+o['ftf']*fr)])
    out=np.array(out); kb=out[:,0].argmax() if True else 0
    print(i,names[y[i]],rpm[i],'band',kb,' '.join(f'{v:5.1f}' for v in out.max(0)))
print('cols: O 2O 3O O-c O+c O-1 O+1 c 2c bsf 2bsf 2bsf-c 2bsf+c')
