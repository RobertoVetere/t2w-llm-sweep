import numpy as np, torch
from iter1 import Net, clean_templates, templates
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for rpm in (1730,1750,1772,1797):
    t=clean_templates(rpm/60); print(rpm,{c:len(v) for c,v in t.items()}, Net(rpm).thresholds)
pred=[];cm=np.zeros((4,4),int)
for i in range(20):
    net=Net(int(r[i]))
    with torch.no_grad(): lo,sc=net(torch.tensor(X[i:i+1,None]),return_scores=True)
    p=int(lo.argmax()); cm[y[i],p]+=1
    print(i,y[i],p,' '.join(f'{v:6.2f}' for v in lo[0].tolist()))
print(cm); print('bal acc',np.mean(np.diag(cm)/cm.sum(1)))
