import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in [0,1]:
    net=tb.HandNet(500.)
    ch=torch.tensor(X[i,0,:24000].reshape(1,1,24000))
    y_=torch.relu(net.fb(ch)); e=net.pool(net.absum(y_)); z=torch.relu(net.fourier(e))
    m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,-1).numpy()
    for k in range(5):
        r=m[k]; o=np.argsort(r)[::-1][:6]
        print(i,k, 'median',np.median(r), 'mean',r.mean(),'std',r.std(), [(tb.FGRID[j],round(r[j]/np.median(r),1)) for j in o])
