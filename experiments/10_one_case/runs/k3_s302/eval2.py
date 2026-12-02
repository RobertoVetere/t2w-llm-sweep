import numpy as np, torch, iter2
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print("ZC",iter2.ZC,"KAPPA_ALARM",iter2.KAPPA_ALARM,"KAPPA0",iter2.KAPPA0)
ok=0
for i in range(8):
    net=iter2.Net(float(rpm[i]))
    with torch.no_grad(): lg,p=net(torch.tensor(X[i:i+1,None,:]),return_parts=True)
    ok+=int(lg.argmax())==y[i]
    print(i,y[i],int(lg.argmax()),np.round(lg[0].numpy(),2),"kmax",round(float(p['kappa'].max()),2))
print("correct",ok,"/8")
