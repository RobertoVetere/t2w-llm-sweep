# Analysis only: z-score of the envelope spectrum at integer shaft harmonics in each window.
import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s135')
import numpy as np, torch, torch.nn as nn
from iter1 import Net
from t2w_base import FGRID, NPH
d=np.load('/tmp/wsp11/OR_opus_s135/cases.npz')
for i in range(6):
    rpm=float(d['rpm'][i]); fr=rpm/60; net=Net(rpm)
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    e=net.pool(net.absum(torch.relu(net.fb(x)))); z=torch.relu(net.fourier(e))
    zs=net.norm(nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(1,5,-1))[0].numpy()
    row=[]
    for n in range(1,21):
        idx=np.abs(FGRID-n*fr)<=1.0
        row.append(zs[:, idx].max() if idx.any() else np.nan)
    print(i,d['y'][i],' '.join('%d:%.1f'%(n+1,v) for n,v in enumerate(row)))
