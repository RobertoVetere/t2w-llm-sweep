import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']; rpm=d['rpm']
for i in range(6):
    net=iter1.Net(float(rpm[i]))
    with torch.no_grad():
        fam,cage=net.scores(X[i:i+1]); out=net(X[i:i+1])
    print(i,y[i],'fam',fam.numpy().round(2),'cage',cage.numpy().round(2),'logits',out.numpy().round(2),'pred',out.argmax(1).item())
