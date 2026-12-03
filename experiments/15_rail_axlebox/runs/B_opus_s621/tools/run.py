import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s621')
import numpy as np, torch, iter1
d=np.load('/tmp/wsp15/B_opus_s621/cases.npz')
for i in range(6):
    net=iter1.Net(float(d['rpm'][i]))
    out,s=net(torch.tensor(d['X'][i:i+1]),return_scores=True)
    print(i,d['y'][i],out.argmax(1).item(),np.round(out.numpy(),2),'fam',np.round(s['fam'].numpy(),2),'cage %.2f'%s['cage'].item())
