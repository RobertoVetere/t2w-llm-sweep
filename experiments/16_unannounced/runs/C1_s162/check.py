import numpy as np, torch
from iter1 import Net, separable_templates
from t2w_base import HandNet
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(separable_templates(1730/60))
for i in range(6):
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        o=Net(float(R[i]))(x)[0].numpy(); o1=HandNet(float(R[i]))(x)[0].numpy()
    print(i,y[i],o.argmax(),np.round(o,2),'v1 B',round(o1[2],2))
for rpm in (1730,1750,1772,1797):
    print(rpm,{c:[round(m,3) for m,_ in l] for c,l in separable_templates(rpm/60).items()})
