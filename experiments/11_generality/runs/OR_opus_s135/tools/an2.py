import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s135')
import numpy as np, torch, torch.nn as nn
from iter1 import Net
from t2w_base import fault_orders, FGRID, NPH
d=np.load('/tmp/wsp11/OR_opus_s135/cases.npz')
o=fault_orders()
for i in range(6):
    rpm=float(d['rpm'][i]); fr=rpm/60; net=Net(rpm)
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    y=torch.relu(net.fb(x)); e=net.pool(net.absum(y)); z=torch.relu(net.fourier(e))
    m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(1,5,-1); zs=net.norm(m)[0].numpy()
    print('case',i,d['y'][i],'rpm',rpm,'BPFO Hz %.1f'%(o['bpfo']*fr), 'rms %.3f'%d['X'][i].std())
    for k in range(3):
        top=np.argsort(zs[k])[::-1][:6]
        print('  band',k,'top bins',[(int(FGRID[j]),round(float(zs[k,j]),1)) for j in top])
        for h in [1,2,3,4]:
            f0=h*o['bpfo']*fr; idx=np.abs(FGRID-f0)<=0.01*f0+1
            j=np.where(idx)[0]; print('    %dxBPFO %.1f'%(h,f0),'bins',FGRID[j].astype(int),'z',np.round(zs[k,j],1))
    print('  scores',np.round(net(x,return_scores=True)[1][0].numpy(),2))
