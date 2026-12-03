import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
d=np.load('/tmp/wsp14/ICU_opus_s501/cases.npz'); X=d['X']
i=int(sys.argv[1]); t0=float(sys.argv[2]) if len(sys.argv)>2 else 0; t1=float(sys.argv[3]) if len(sys.argv)>3 else 16
t=np.arange(4000)/250
s=(t>=t0)&(t<=t1)
f,ax=plt.subplots(4,1,figsize=(18,10),sharex=True)
for c in range(4): ax[c].plot(t[s],X[i,c,s],lw=0.7); ax[c].grid(True)
ax[3].set_xticks(np.arange(t0,t1+0.01,0.5 if t1-t0<=8 else 1))
plt.tight_layout(); plt.savefig(f'/tmp/wsp14/ICU_opus_s501/tools/case{i}_{int(t0)}_{int(t1)}.png',dpi=70)
