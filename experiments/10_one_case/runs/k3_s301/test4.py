import numpy as np, torch
from iter1 import Net as N1
from iter2 import Net as N2
from t2w_base import HandNet, fault_orders, FS, WIN
from scipy.signal import lfilter, iirpeak
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
C=['N','IR','B','OR']
print('--- cases')
for i in range(8):
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad(): o,sc,s=N2(float(rpm[i]))(x,True)
    print(i,C[y[i]],'pred',C[int(o.argmax())],o.numpy().round(2),'s=%.2f'%s)
rng=np.random.default_rng(21)
print('--- healthy coloured Gaussian (60 each): false-alarm counts iter1 / iter2, iter2 s max')
for f0,Q in [(None,None),(1500,40),(2500,60),(3300,30),(4500,15),(5200,80),(8000,50)]:
    r=1750.; xs=[]
    for k in range(60):
        w=rng.standard_normal(WIN+2000)
        if f0: b_,a_=iirpeak(f0,Q,FS); w=lfilter(b_,a_,w)+0.05*w
        t=np.arange(WIN+2000)/FS; w=w*(1+0.3*np.cos(2*np.pi*4*r/60*t))   # shaft-synchronous AM
        xs.append(w[2000:])
    x=torch.tensor(np.array(xs)[:,None],dtype=torch.float32)
    with torch.no_grad():
        o1=N1(r)(x); o2,_,s2=N2(r)(x,True)
    print(f0,Q,'iter1 non-N',int((o1.argmax(1)!=0).sum()),'iter2 non-N',int((o2.argmax(1)!=0).sum()),'s2 mean %.2f std %.3f max %.2f'%(s2.mean(),s2.std(),s2.max()))
