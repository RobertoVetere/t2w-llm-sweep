import numpy as np, torch, iter1
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print("ZC",iter1.ZC,"KAPPA0",iter1.KAPPA0)
for i in range(8):
    net=iter1.Net(float(rpm[i]))
    with torch.no_grad():
        lg,p=net(torch.tensor(X[i:i+1,None,:]),return_parts=True)
    print(i,y[i],int(lg.argmax()),np.round(lg[0].numpy(),2),"kappa",np.round(p['kappa'][0].numpy(),2))
