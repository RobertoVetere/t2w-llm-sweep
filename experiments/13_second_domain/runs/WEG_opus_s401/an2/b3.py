import numpy as np
exec(open('an2/b2.py').read().split('for i in range(6)')[0])
for i in range(6):
    f0,f,db=spec(X[i,0].astype(float))
    pk=[j for j in range(1,len(db)-1) if db[j]>=db[j-1] and db[j]>=db[j+1] and f[j]>200]
    pk=sorted(pk,key=lambda j:-db[j])[:14]
    print(i,d['y'][i],' '.join('%.1f(%.3f):%.0f'%(f[j],f[j]/f0,db[j]) for j in sorted(pk)))
