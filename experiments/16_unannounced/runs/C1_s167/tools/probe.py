import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C1_s167')
import t2w_base as tb
d=np.load('/tmp/wsp16/C1_s167/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print(o)
for i in range(6):
    net=tb.HandNet(float(R[i])); x=torch.tensor(X[i][None,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,net.F); zs=net.norm(m).numpy()
    fr=R[i]/60
    def at(f):
        idx=np.abs(tb.FGRID-f)<=0.01*f+1.0
        return zs[:,idx].max(1) if idx.any() else np.full(5,np.nan)
    print(i,y[i],R[i],'rms',X[i].std(), 'kurt', ((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for name,f in [('fr',fr),('2fr',2*fr),('bpfi',o['bpfi']*fr),('bpfi-fr',(o['bpfi']-1)*fr),('bpfi+fr',(o['bpfi']+1)*fr),('2bpfi',2*o['bpfi']*fr),('2bpfi-fr',(2*o['bpfi']-1)*fr),('2bpfi+fr',(2*o['bpfi']+1)*fr),('3bpfi',3*o['bpfi']*fr),('bpfo',o['bpfo']*fr),('2bpfo',2*o['bpfo']*fr),('3bpfo',3*o['bpfo']*fr),('bsf',o['bsf']*fr),('2bsf',2*o['bsf']*fr),('4bsf',4*o['bsf']*fr)]:
        print(f'  {name:9s} {f:7.1f}', np.round(at(f),1))
    top=np.argsort(zs.max(0))[::-1][:8]; print('  top', [(tb.FGRID[t], round(float(zs.max(0)[t]),1)) for t in top])
