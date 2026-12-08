import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X']).unsqueeze(1)
o=tb.fault_orders()
for r in (1730,1750,1772,1797):
    n=iter1.Net(r); fr=r/60
    kept=[round(m,3) for m in iter1.ball_candidates(o) if any(abs(tb.FGRID[s[len(s)//2]]-m*fr)<3 for s in [np.where(n.gather1.weight[i*n.S1].numpy()>0)[0] for i in range(n.n_single)])]
    print(r, n.n_single, kept)
for i in range(5):
    net=iter1.Net(int(d['rpm'][i])); v1=tb.HandNet(int(d['rpm'][i]))
    with torch.no_grad():
        print(i, net(X[i:i+1]).numpy().round(2), v1(X[i:i+1]).numpy().round(2))
