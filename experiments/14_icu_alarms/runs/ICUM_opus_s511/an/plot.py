import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=np.load('cases.npz'); X=d['X']; y=d['y']
for b in range(6):
  fig,ax=plt.subplots(4,1,figsize=(18,9),sharex=True)
  t=np.arange(4000)/250-16
  for c in range(4): ax[c].plot(t,X[b,c],lw=.6); ax[c].grid()
  ax[0].set_title(f'case {b} y={y[b]}'); plt.tight_layout(); plt.savefig(f'an/case{b}.png',dpi=60); plt.close()
