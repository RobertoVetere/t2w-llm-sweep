import sys, numpy as np, torch
sys.path.insert(0,'.')
import importlib; m=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for i in range(6):
    n=m.Net(float(d['rpm'][i])); out=n(X[i:i+1])
    print(i, d['y'][i], out.numpy().round(2), int(out.argmax()))
n=m.Net(500.0); print(n.lines, n.ntests)
