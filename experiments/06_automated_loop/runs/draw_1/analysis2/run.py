import sys; sys.path.insert(0,'.')
import numpy as np, torch, importlib
mod=importlib.import_module(sys.argv[1])
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']; names=['N','IR','B','OR']
C=np.zeros((4,4),int)
for i in range(20):
    net=mod.Net(float(rpm[i]))
    with torch.no_grad(): out,sc=net(torch.tensor(X[i]).view(1,1,-1),return_scores=True)
    p=int(out.argmax()); C[y[i],p]+=1
    print(i,names[y[i]],names[p],' '.join(f'{v:6.2f}' for v in out[0]),'| scores',' '.join(f'{v:6.2f}' for v in sc[0]))
print(C); print('bal acc',np.mean(np.diag(C)/C.sum(1)))
# scale invariance
net=mod.Net(1730.)
x=torch.tensor(X[15]).view(1,1,-1)
with torch.no_grad(): print('x1',net(x),'\nx9.81',net(x*9.81),'\nx1e-3',net(x*1e-3))
