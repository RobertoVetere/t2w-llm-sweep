import numpy as np, torch, iter2
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for r in (200,2000):
    n=iter2.Net(r); print(r, n.kept)
    B=6
    with torch.no_grad():
        x=X[:, :, :192000]
        e=n.pool(n.absum(torch.relu(n.fb(x))))[..., :n.L]
        e=(e-e.mean(-1,keepdim=True))*n.hann
        A=torch.fft.rfft(e,dim=-1).abs()
        med=A[...,n.blo:n.bhi].median(-1,keepdim=True).values
        g=A.index_select(-1,n.gidx).view(B,n.K,n.nl,n.S).amax(-1)
        r_=(g/(med*n.cfar))
    print(' cfar', n.cfar.numpy().round(2))
    for i in range(1,6):
        k=int(torch.argmax(n.harm(torch.log(torch.clamp(r_,1,10)))[i].amax(0)[1]*0+torch.argmax(n.harm(torch.log(torch.clamp(r_,1,10)))[i][:,1])))
        print(i,'band',k, r_[i,k].numpy().round(2))
    # background shape: median in 4 sub-ranges
    f=np.fft.rfftfreq(n.L,1/iter2.FENV)
    for i in (1,):
        for k in range(5):
            a=A[i,k].numpy(); print(' shape band',k,[round(float(np.median(a[(f>lo)&(f<lo*2)])),3) for lo in (2,8,32,128,512)])
