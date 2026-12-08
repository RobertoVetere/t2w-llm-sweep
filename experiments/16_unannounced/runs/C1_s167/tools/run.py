import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C1_s167')
import iter1
d=np.load('/tmp/wsp16/C1_s167/cases.npz')
for i in range(6):
    o=iter1.Net(float(d['rpm'][i]))(torch.tensor(d['X'][i][None,None]))[0]
    print(i,d['y'][i],int(o.argmax()),np.round(o.numpy(),2))
