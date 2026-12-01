import numpy as np, sys, os
sys.path.insert(0,'.'); sys.path.insert(0,'_analysis')
exec(open('_analysis/proto.py').read().split('C=np.zeros')[0].replace("SLIP=float(sys.argv[1]) if len(sys.argv)>1 else 0.05","SLIP=0.05").replace("EXPL=int(sys.argv[2]) if len(sys.argv)>2 else 1","EXPL=0"))
FG=FGRID
for i in [int(a) for a in sys.argv[1:]]:
    zs,oc=zspec(i); fr=rpm[i]/60
    print('case',i)
    for k in range(2):
        for order in np.arange(0.3,8,0.01):
            pass
        z=zs[k]; lm=np.where((z[1:-1]>z[:-2])&(z[1:-1]>z[2:]))[0]+1
        top=lm[np.argsort(-z[lm])][:14]
        print(' b%d'%k,' '.join(f'{FG[t]/fr:.3f}x({z[t]:.1f})' for t in sorted(top)))
