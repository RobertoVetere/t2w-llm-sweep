import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X'])
h=tb.HandNet(500)
for i in range(6):
    ch=X[i:i+1,:,:].reshape(8,1,24000)
    out,sc=h(ch,return_scores=True)
    print(i, sc.numpy().round(2).tolist())
