import numpy as np, torch
import iter1; d=np.load('cases.npz');X=torch.tensor(d['X'])
n=iter1.Net(500)
with torch.no_grad():
    for i in range(6):
        e=n.pool(n.absum(torch.relu(n.fb(X[i:i+1]))));e=e-e.mean(-1,keepdim=True)
        sp=torch.fft.rfft(e*n.win,n=n.NFFT).abs();med=sp[...,n.ref_idx].median(-1,keepdim=True).values
        pk=((sp/med).unsqueeze(-2)*n.masks).amax(-1)[0]
        print(i);print(pk.numpy().round(1))
