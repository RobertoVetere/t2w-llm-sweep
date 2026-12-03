import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=iter1.Net(500)
with torch.no_grad():
    s=net.scores(X); out=net(X)
for i in range(6):
    print(i,d['y'][i],'fam IR,spin,cage,OR',np.round(s[i].numpy(),2),'logits',np.round(out[i].numpy(),2),'pred',out[i].argmax().item())
