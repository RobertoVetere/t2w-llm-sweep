import numpy as np, torch, iter2, t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X'])
o=tb.fault_orders(); print({k:round(v,4) for k,v in o.items()}, 'bpfi-3',o['bpfi']-3, '2bsf+ftf',2*o['bsf']+o['ftf'])
n=iter2.Net(500); print(n.kept); print(n.harm.weight.numpy().round(3))
with torch.no_grad():
    x=X; B=6
    e=n.pool(n.absum(torch.relu(n.fb(x))))[..., :n.L]
    e=(e-e.mean(-1,keepdim=True))*n.hann
    A=torch.fft.rfft(e,dim=-1).abs()
    med=A.index_select(-1,n.ridx).view(B,n.K,n.nl,n.nref).median(-1).values
    g=A.index_select(-1,n.gidx).view(B,n.K,n.nl,n.S).amax(-1)
    r=g/(med*n.cfar)
for k in range(5): print(k, r[0,k].numpy().round(2))
