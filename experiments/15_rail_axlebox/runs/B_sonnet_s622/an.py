import numpy as np, torch, t2w_base as t
d=np.load('cases.npz'); X=d['X'];rpm=d['rpm'];print(rpm,d['y'])
o=t.fault_orders();print(o)
for i in range(6):
    net=t.Net(rpm[i]); 
    xs=torch.tensor(X[i:i+1]); ch=xs.reshape(8,1,24000)
    out,sc=net.v1(ch,return_scores=True)
    print(i,out.mean(0).detach().numpy().round(2),'scores per chunk max-band:',sc.detach().numpy().round(2).tolist()[:3])
