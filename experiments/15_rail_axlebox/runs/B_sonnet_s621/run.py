import numpy as np, torch, importlib, sys
m=importlib.import_module(sys.argv[1]); d=np.load('cases.npz')
X=torch.tensor(d['X']); 
for i in range(6):
    n=m.Net(float(d['rpm'][i]))
    with torch.no_grad():
        sc=n.scores(X[i:i+1]) if hasattr(n,'scores') else None
        print(i,int(d['y'][i]),n(X[i:i+1]).numpy().round(2), None if sc is None else sc.numpy().round(2))
