import numpy as np, torch, sys, os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib; mod=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'cases.npz')); X,y,rpm=d['X'],d['y'],d['rpm']
C=np.zeros((4,4),int)
for i in range(20):
    net=mod.Net(float(rpm[i]))
    with torch.no_grad(): out,sc,oc=net(torch.tensor(X[i]).view(1,1,-1),True)
    p=int(out.argmax()); C[y[i],p]+=1
    print(i,y[i],p,' '.join(f"{v:6.2f}" for v in out[0].tolist()),'| sc',' '.join(f"{v:.2f}" for v in sc[0].tolist()),'oct %.2f'%oc.item(), '' if p==y[i] else '  <-- WRONG')
print(C); print('bal acc', np.mean(np.diag(C)/C.sum(1)))
print('explained', net.explained)
