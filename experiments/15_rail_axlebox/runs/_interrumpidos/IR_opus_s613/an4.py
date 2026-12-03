import numpy as np, torch, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net(500)
x=X[:, :, :192000]
e=n.pool(n.absum(torch.relu(n.fb(x)))); e=e-e.mean(-1,keepdim=True)
spec=torch.fft.rfft(e*n.hann,dim=-1).abs().numpy()
f=np.fft.rfftfreq(n.L,1/iter1.FENV); o=f/(500/60)
for i in range(6):
    s=spec[i,0]  # band 0
    meds=[np.median(s[(o>=a)&(o<a+4)]) for a in range(0,40,4)]
    print(i, ' '.join('%.2e'%m for m in meds), 'global %.2e'%np.median(s[n.floor_idx.numpy()]))
