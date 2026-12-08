import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(6):
    net=tb.HandNet(float(R[i]))
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,net.F); zs=net.norm(m).numpy()
    fr=R[i]/60
    print('case',i,'y',y[i],'rpm',R[i], 'rms',X[i].std(), 'kurt', ((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    def at(f,k):
        idx=np.where(np.abs(tb.FGRID-f)<=0.01*f+1)[0]; return zs[k,idx].max() if len(idx) else np.nan
    for k in range(3):
        s=[]
        for n in [1,2,3,4]:
            f=n*o['bpfi']*fr
            s.append(f"I{n}:{at(f,k):.1f}({at(f-fr,k):.1f},{at(f+fr,k):.1f})")
        s.append(f"O1:{at(o['bpfo']*fr,k):.1f} O2:{at(2*o['bpfo']*fr,k):.1f} O3:{at(3*o['bpfo']*fr,k):.1f}")
        s.append(f"B1:{at(o['bsf']*fr,k):.1f} B2:{at(2*o['bsf']*fr,k):.1f} B4:{at(4*o['bsf']*fr,k):.1f}")
        s.append(f"1x:{at(fr,k):.1f} 2x:{at(2*fr,k):.1f}")
        top=np.argsort(zs[k])[::-1][:6]
        print(' band',k,' '.join(s),' top',[(int(tb.FGRID[t]),round(float(zs[k,t]),1)) for t in top])
