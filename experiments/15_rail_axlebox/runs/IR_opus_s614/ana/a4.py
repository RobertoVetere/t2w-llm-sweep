import numpy as np,torch,sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz');X=torch.tensor(d['X'])
rpm=float(sys.argv[1]) if len(sys.argv)>1 else 500
n=iter1.Net(rpm)
with torch.no_grad():
    x=X-X.mean(-1,keepdim=True);x=x/x.pow(2).mean(-1,keepdim=True).sqrt()
    e=n.pool(n.fb(x).abs());seg=e.unfold(-1,n.L,n.hop);seg=seg-seg.mean(-1,keepdim=True)
    spec=torch.fft.rfft(seg*n.hann,dim=-1).abs().mean(2)
    bgv=spec[...,n.bg];mu=bgv.median(-1,keepdim=True).values
    sd=1.4826*(bgv-mu).abs().median(-1,keepdim=True).values
    zs=(spec-mu)/sd
    g=zs[...,n.G].max(-1).values
np.set_printoptions(linewidth=200)
for i in range(6):
    print(i);print(np.round(g[i].numpy(),1))
