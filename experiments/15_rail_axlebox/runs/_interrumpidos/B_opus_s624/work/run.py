import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s624')
import numpy as np, torch, iter1
d=np.load('/tmp/wsp15/B_opus_s624/cases.npz'); X=torch.tensor(d['X'])
for i in range(6):
    n=iter1.Net(float(d['rpm'][i])); 
    with torch.no_grad():
        s=n.scores(X[i:i+1]); out=n(X[i:i+1])
    print(i,d['y'][i],'scores IR,Bspin,OR,cage',[round(float(v),2) for v in s],'logits',[round(v,2) for v in out[0].tolist()],'pred',int(out.argmax()))
