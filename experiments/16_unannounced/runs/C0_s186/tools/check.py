import sys; sys.path.insert(0,'/tmp/wsp16/C0_s186')
import numpy as np, torch, t2w_base as T, iter1
d=np.load('/tmp/wsp16/C0_s186/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for r in sorted(set(R.tolist())|{1797,1772}):
    tpl=iter1.templates(); fr=r/60
    kept={n:[round(m,3) for m,_ in l if n=='B' or not iter1.ambiguous(m,fr,[mm for n2,ll in tpl.items() if n2!=n for mm,_ in ll])] for n,l in tpl.items()}
    print(r,kept)
for i in range(5):
    net=iter1.Net(int(R[i])); old=T.HandNet(int(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad(): o=net(x)[0].numpy(); ov=old(x)[0].numpy()
    print(i,y[i],o.round(2),o.argmax(), 'B same:',np.isclose(o[2],ov[2]))
