import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C1_s164')
import t2w_base as tb
d=np.load('/tmp/wsp16/C1_s164/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(6):
    net=tb.HandNet(float(R[i]))
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(net.K,1,-1),8,8).view(net.K,net.F)
        zs=net.norm(m).numpy()
    fr=R[i]/60
    print('case',i,'y',y[i],'rpm',R[i], 'rms',X[i].std(), 'kurt', ((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    def at(f,k):
        idx=np.where(np.abs(tb.FGRID-f)<=0.01*f+1)[0]; return zs[k,idx].max() if len(idx) else np.nan
    names=[('1x',1),('2x',2),('3x',3),('BPFI',o['bpfi']),('BPFI-1',o['bpfi']-1),('BPFI+1',o['bpfi']+1),('2BPFI',2*o['bpfi']),('2BPFI-1',2*o['bpfi']-1),('2BPFI+1',2*o['bpfi']+1),('3BPFI',3*o['bpfi']),('BPFO',o['bpfo']),('2BPFO',2*o['bpfo']),('3BPFO',3*o['bpfo']),('BSF',o['bsf']),('2BSF',2*o['bsf']),('4BSF',4*o['bsf'])]
    for k in range(2):
        print(' band',k,' '.join(f'{n}={at(m_*fr,k):.1f}' for n,m_ in names), 'max',zs[k].max().round(1),'@',tb.FGRID[zs[k].argmax()])
    top=np.argsort(-zs[:2].max(0))[:8]; print(' top', [(tb.FGRID[t], round(t and zs[:2,t].max(),1), round(tb.FGRID[t]/fr,2)) for t in top])
