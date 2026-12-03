import numpy as np, torch, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for r in [200,500,1000,2000]:
    n=iter1.Net(r); print(r,{c:len(v) for c,v in n.sel.items()}, n.bg_valid.sum(1).min().item())
n=iter1.Net(500)
print({c:[round(f/ (500/60),2) for f,_ in v] for c,v in n.sel.items()})
with torch.no_grad(): out=n(X)
print(out.numpy().round(3), out.argmax(1).numpy(), d['y'])
