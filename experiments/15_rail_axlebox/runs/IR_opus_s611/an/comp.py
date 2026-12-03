import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz')
net=iter1.Net(500.)
print(net.fam.weight.numpy().round(2))
x=torch.tensor(d['X'][:6])
with torch.no_grad():
    x=x-x.mean(-1,keepdim=True)
    e=net.pool(torch.abs(net.fb(x))); e=e-e.mean(-1,keepdim=True)
    E=torch.abs(torch.fft.rfft(e*net.hann,dim=-1))
    fl=E[...,net.bg_lo:net.bg_hi].median(-1,keepdim=True).values
    R=E/fl; p=R[...,net.idx].amax(-1)
    np.set_printoptions(linewidth=200)
    for i in range(6): print(i); print(p[i].numpy().round(1))
