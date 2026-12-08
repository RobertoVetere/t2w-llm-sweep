import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(X.shape,y,rpm, X.std(1))
o=tb.fault_orders(); print(o)
for i in range(5):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x)))); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(1,5,-1); zs=net.norm(m)[0].numpy()
    fr=rpm[i]/60
    for k in range(5):
        top=np.argsort(zs[k])[::-1][:4]
        print(i,k,[(tb.FGRID[t],round(float(zs[k,t]),1),round(tb.FGRID[t]/fr,2)) for t in top])
