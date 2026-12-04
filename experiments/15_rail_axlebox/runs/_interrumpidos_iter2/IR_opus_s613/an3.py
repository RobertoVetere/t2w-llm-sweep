import numpy as np, torch, iter2, sys
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
x=torch.tensor(X)
for r in (200,300,500,800,1200,2000):
    n=iter2.Net(r)
    with torch.no_grad(): s=n.scores(x).numpy()
    print(r, 'S max', n.S, 'healthy max', s[1:].max(0).round(2), 'case0', s[0].round(2))
