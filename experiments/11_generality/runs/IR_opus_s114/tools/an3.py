import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
from iter1 import Net
from t2w_base import FGRID
d=np.load('/tmp/wsp11/IR_opus_s114/cases.npz')
X,y,rpm=d['X'],d['y'],d['rpm']
b=5.4152
lines={'b-4':b-4,'b-3':b-3,'b-2':b-2,'b-1':b-1,'b':b,'b+1':b+1,'b+2':b+2,'2b-1':2*b-1,'2b':2*b,'2b+1':2*b+1,'1x':1,'2x':2,'3x':3}
for i in range(6):
    net=Net(float(rpm[i])); x=torch.tensor(X[i:i+1,None]); fr=rpm[i]/60
    e=net.pool(net.absum(torch.relu(net.fb(x)))); z=torch.relu(net.fourier(e))
    m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,net.F); zs=net.norm(m).numpy()
    out=[]
    for k in range(2):
        r=[]
        for n,o in lines.items():
            f0=o*fr; idx=np.abs(FGRID-f0)<=0.01*f0+1
            r.append(f"{n}:{zs[k,idx].max():.1f}")
        out.append(' '.join(r))
    print(i,y[i],'\n  ',out[0],'\n  ',out[1])
x=X; import scipy.stats as st
print('kurt',[round(float(st.kurtosis(v,fisher=False)),2) for v in X],'rms',[round(float(v.std()),3) for v in X])
