import numpy as np, torch, t2w_base as T
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=T.HandNet(500)
for i in range(6):
  ch=X[i:i+1,:,:].reshape(8,1,24000)
  out,sc=net(ch,return_scores=True)
  print(i, np.round(sc[:,2].numpy(),2))
