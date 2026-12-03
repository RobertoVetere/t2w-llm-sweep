import numpy as np
d=np.load('cases.npz'); X=d['X']
for i in range(6): print(i,X[i].std(),np.abs(X[i]).max(), np.percentile(np.abs(X[i]),99.9)/X[i].std())
