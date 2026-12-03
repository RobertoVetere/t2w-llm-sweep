import sys,numpy as np,torch
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz');n=iter1.Net({'P':1,'rated_slip':0.042})
print(n(torch.tensor(d['X'])).numpy().round(2),d['y'])
