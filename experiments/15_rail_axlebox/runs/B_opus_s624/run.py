import numpy as np, torch, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X']); y=d['y']; rpm=d['rpm']
torch.set_printoptions(precision=2, sci_mode=False)
for i in range(6):
    net=iter1.Net(float(rpm[i]))
    with torch.no_grad():
        s=net.family_scores(X[i:i+1]); out=net(X[i:i+1])
    print(i,y[i],'fam(cage,bsf,or,ir)',s.numpy().round(2),'logits',out.numpy().round(2),'pred',out.argmax(1).item())
