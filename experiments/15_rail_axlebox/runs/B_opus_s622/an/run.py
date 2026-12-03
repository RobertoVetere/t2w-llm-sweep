import numpy as np, torch, sys, time
sys.path.insert(0,'.')
from iter1 import Net
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']
t=time.time(); net=Net(500); print(net.class_bins)
with torch.no_grad():
    s=net.scores(X); out=net(X)
print('time',time.time()-t)
for i in range(6):
    print(i,y[i],out[i].numpy().round(1), 'pred',int(out[i].argmax()))
    print('   bands IR',s[i,:,0].numpy().round(1)); print('   bands B ',s[i,:,1].numpy().round(1)); print('   bands OR',s[i,:,2].numpy().round(1))
