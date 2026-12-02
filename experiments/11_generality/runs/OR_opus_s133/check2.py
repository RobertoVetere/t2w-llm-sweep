import numpy as np, torch, t2w_base as tb, iter1, iter2
d=np.load('cases.npz')
for r in (1730,1750,1772,1797):
    n=iter2.Net(r); fr=r/60; o=tb.fault_orders()
    print(r,[ (round(h*o['bpfo']*fr,1), tb.FGRID[n.gather.weight[(7+j)*n.S:(8+j)*n.S].argmax(1).numpy()].tolist()) for j,h in enumerate([1,2])])
for i in range(6):
    x=torch.tensor(d['X'][i:i+1,None]); r=float(d['rpm'][i])
    o=iter2.Net(r)(x)[0]; o1=iter1.Net(r)(x)[0]; o0=tb.HandNet(r)(x)[0]
    print(i,d['y'][i],o.argmax().item(),np.round(o.numpy(),2),'iter1',np.round(o1.numpy(),2),'IR/B==v1:',torch.allclose(o[:3],o0[:3]))
