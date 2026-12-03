import numpy as np, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); fr=500/60
o=tb.fault_orders()
N=len(X[0]); fs=48000; df=fs/N
fx=np.fft.rfftfreq(N,1/fs)
bands=[(1000,2000),(1500,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000),(8000,12000),(10000,16000),(16000,22000)]
def win(lines):
    m=np.zeros(len(fx),bool)
    for lo,hi in lines: m|=(fx>=lo)&(fx<=hi)
    return m
def tolw(f): return 0.02*f+2*df
OR=win([(k*o['bpfo']*fr-tolw(k*o['bpfo']*fr),k*o['bpfo']*fr+tolw(k*o['bpfo']*fr)) for k in (1,2,3)])
IRl=[o['bpfi'],2*o['bpfi'],o['bpfi']-1,o['bpfi']+1]
IR=win([(f*fr-tolw(f*fr),f*fr+tolw(f*fr)) for f in IRl])
Bl=[]
for h in (1,2):
    c=h*2*o['bsf']*fr; Bl.append((c*0.97-o['ftf']*fr-2*df, c*1.01+o['ftf']*fr+2*df))
B=win(Bl)
SH=win([(k*fr-0.005*k*fr-df,k*fr+0.005*k*fr+df) for k in range(1,40)])
B&=~OR&~IR&~SH; OR&=~SH; IR&=~SH
ref=(fx>=0.3*fr)&(fx<=15*fr)
print('nbins IR B OR',IR.sum(),B.sum(),OR.sum())
for i,x in enumerate(X):
    Xf=np.fft.rfft(x)
    row=[]
    for lo,hi in bands:
        H=((fx>=lo)&(fx<=hi)).astype(float)
        a=np.fft.ifft(np.concatenate([2*Xf*H, np.zeros(N-len(Xf))]))
        e=np.abs(a); e-=e.mean()
        P=np.abs(np.fft.rfft(e*np.hanning(N)))**2
        Pn=P/np.median(P[ref])*np.log(2)
        z=[(Pn[m].mean()-1)*np.sqrt(m.sum()/1.5) for m in (IR,B,OR)]
        row.append(z)
    row=np.array(row)
    print(i,' '.join('[%5.1f %5.1f %5.1f]'%tuple(r) for r in row))
