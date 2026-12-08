import numpy as np, torch
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
o=tb.fault_orders(); print(o)
for i in range(6):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i][None,None])
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F)
    zs=net.norm(m)[0].numpy()
    fr=rpm[i]/60
    print('win',i,'y',y[i],'fr',fr, 'rms',X[i].std(), 'kurt', ((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for k in range(3):
        top=np.argsort(zs[k])[::-1][:10]
        print(' band',k,[(int(tb.FGRID[t]),round(tb.FGRID[t]/fr,2),round(float(zs[k][t]),1)) for t in top])
