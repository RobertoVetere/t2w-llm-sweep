import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i:i+1,None]); r=float(d['rpm'][i])
    o=iter1.Net(r)(x)[0]; o1=tb.HandNet(r)(x)[0]
    print(i,d['y'][i],o.argmax().item(),np.round(o.numpy(),2),'v1 IR/B same:',torch.allclose(o[:3],o1[:3]))
