import sys,time; sys.path.insert(0,'/tmp/wsp15/OR_opus_s604')
import numpy as np,torch,iter1,math
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz');X=torch.tensor(d['X'])
t=time.time(); n=iter1.Net(500); print('K',n.K)
o,sc=n(X,return_scores=True)
print('ratio scores (IR,B,OR):\n',np.exp(sc.numpy()).round(2)); print('pred',o.argmax(1).tolist(),'true',d['y'].tolist(), '%.1fs'%(time.time()-t))
