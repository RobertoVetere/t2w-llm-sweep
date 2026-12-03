import numpy as np, torch, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']; rpm=d['rpm']
for i in range(6):
    net=iter1.Net(float(rpm[i]))
    with torch.no_grad():
        sc=net.scores(X[i:i+1]); out=net(X[i:i+1])
    print(i,y[i],'scores ir,b,or,cage',np.round(sc.numpy()[0],2),'logits',np.round(out.numpy()[0],2),'pred',int(out.argmax()))
