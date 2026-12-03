import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz')
for i in range(6):
    net=iter1.Net(float(d['rpm'][i]))
    out,sc=net(torch.tensor(d['X'][i:i+1]),return_scores=True)
    print(i,d['y'][i],out.numpy().round(2),out.argmax().item())
print('n_eff',net.n_eff,'thr',net.thr,'Lseg',net.Lseg,'nslip',len(net.slips))
