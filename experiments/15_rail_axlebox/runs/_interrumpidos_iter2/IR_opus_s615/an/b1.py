import numpy as np, torch, importlib, sys; MOD=importlib.import_module(sys.argv[1])
d=np.load('cases.npz'); X=torch.tensor(d['X']); print(d['rpm'], d['y'])
for r in [470,480,490,500,510,520,530]:
    n=MOD.Net(r)
    with torch.no_grad(): s=n.scores(X)
    print(r, np.round(s.numpy()-np.log(2),2).tolist())
# kurtosis per case
for i in range(6):
    x=X[i,0].numpy(); print(i, float(((x-x.mean())**4).mean()/x.var()**2), float(x.std()))
