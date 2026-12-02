import numpy as np, torch
from t2w_base import *
rng=np.random.default_rng(5)
for r in (1730,1797):
    net=HandNet(r)
    x=torch.tensor(rng.standard_normal((200,1,WIN)),dtype=torch.float32)
    with torch.no_grad(): _,sc=net(x,True)
    sc=sc.numpy()
    for c,n in enumerate(['IR','B','OR']):
        print(r,n,'mean %.2f p95 %.2f p99 %.2f max %.2f'%(sc[:,c].mean(),*np.percentile(sc[:,c],[95,99]),sc[:,c].max()))
