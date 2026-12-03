import numpy as np,torch,sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz');X=torch.tensor(d['X'])
n=iter1.Net(500)
x=X[:1]
with torch.no_grad():
    x=x-x.mean(-1,keepdim=True);x=x/x.pow(2).mean(-1,keepdim=True).sqrt()
    e=n.pool(n.fb(x).abs());seg=e.unfold(-1,n.L,n.hop);seg=seg-seg.mean(-1,keepdim=True)
    spec=torch.fft.rfft(seg*n.hann,dim=-1).abs().mean(2)
    bgv=spec[...,n.bg];mu=bgv.mean(-1,keepdim=True);sd=bgv.std(-1,keepdim=True)
    med=bgv.median(-1,keepdim=True).values
    zs=(spec-mu)/sd
    g=zs[...,n.G].max(-1).values
print(np.round(g[0].numpy(),1))
print('mu/med',(mu/med).squeeze(),'sd/med',(sd/med).squeeze())
print(n.harm.weight)
