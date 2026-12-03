import numpy as np, torch, iter1, sys
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for i in range(6):
  net=iter1.Net(float(r[i])); x=torch.tensor(X[i:i+1])
  with torch.no_grad(): lo=net(x)[0].numpy()
  print(i,y[i],lo.round(2),lo.argmax())
# robustness: other rpms on healthy data (wrong speed -> should stay Normal) 
for rp in [200,350,800,1500,2000]:
  net=iter1.Net(rp)
  with torch.no_grad(): lo=net(torch.tensor(X)).numpy()
  print(rp,lo.round(2).tolist())
