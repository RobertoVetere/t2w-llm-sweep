import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C1_s164')
import iter1, t2w_base as tb
d=np.load('/tmp/wsp16/C1_s164/cases.npz')
for i in range(6):
    n=iter1.Net(float(d['rpm'][i])); n1=tb.HandNet(float(d['rpm'][i]))
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    with torch.no_grad(): o=n(x)[0]; o1=n1(x)[0]
    print(i,d['y'][i],o.argmax().item(),np.round(o.numpy(),2),'| v1 B',round(o1[2].item(),3),'new B',round(o[2].item(),3))
print(iter1.resolved_templates(1730/60))
