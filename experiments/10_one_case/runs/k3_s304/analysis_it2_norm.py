import numpy as np, torch, torch.nn as nn
from t2w_base import HandNet, NPH
def bandscores(rpm, X, G=1e3):
    b=HandNet(float(rpm)); x=torch.tensor(np.asarray(X)[:,None,:],dtype=torch.float32)
    with torch.no_grad():
        e=b.pool(b.absum(torch.relu(b.fb(x)))); e=e/e.mean(-1,keepdim=True)*G
        z=torch.relu(b.fourier(e)); Bn,K,_=z.shape
        m=nn.functional.max_pool1d(z.view(Bn*K,1,-1),NPH,NPH).view(Bn,K,b.F); zs=b.norm(m)
        g=b.slotmax(b.gather(zs).view(Bn*K,1,-1)).view(Bn,K,b.nh); sc=b.harm(g)
    return sc.numpy()
if __name__=='__main__':
    d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
    for i in range(8):
        sc=bandscores(r[i],X[i:i+1])[0]
        print(i,y[i],'IR',np.round(sc[:,0],2),'B',np.round(sc[:,1],2),'OR',np.round(sc[:,2],2))
