import numpy as np, torch
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
comps={'BPFI':o['bpfi'],'BPFI-1':o['bpfi']-1,'BPFI+1':o['bpfi']+1,'BPFI-2':o['bpfi']-2,'BPFI+2':o['bpfi']+2,'2BPFI':2*o['bpfi'],'2BPFI-1':2*o['bpfi']-1,'2BPFI+1':2*o['bpfi']+1,
 'BPFO':o['bpfo'],'2BPFO':2*o['bpfo'],'3BPFO':3*o['bpfo'],'BSF':o['bsf'],'2BSF':2*o['bsf'],'4BSF':4*o['bsf'],'1x':1,'2x':2,'4x':4}
for i in range(6):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i][None,None])
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F)
    zs=net.norm(m)[0].numpy(); fr=rpm[i]/60
    print('win',i,'y',y[i])
    for k in range(3):
        row=[]
        for n,c in comps.items():
            f0=c*fr; idx=np.where(np.abs(tb.FGRID-f0)<=0.01*f0+1)[0]
            row.append(f'{n}:{zs[k][idx].max():.1f}')
        print('  b',k,' '.join(row))
