import sys; sys.path.insert(0,'/tmp/wsp13/WEG_opus_s404')
import numpy as np, torch, math
import t2w_base as tb
d=np.load('/tmp/wsp13/WEG_opus_s404/cases.npz'); X=torch.tensor(d['X']); y=d['y']; load=d['load']
m={'P':1,'rated_slip':0.042}
net=tb.Net(m); F=net.features(X)
print(net(X))
bh=F['bin_hz']; print('bin',bh,'nfft',F['nfft'])
for i in range(6):
    f=float(F['f0'][i]); k0=int(F['k0'][i]); r=F['rel_db'][i]; fl=float(net.floor_db(F,i))
    print(f'case {i} y={y[i]} load={load[i]} f0={f:.4f} floor={fl:.1f}')
    # local peaks within 0..20 Hz offsets each side
    for side in (-1,1):
        s=[]
        for o in range(int(3/bh), int(20/bh)):
            k=k0+side*o
            if r[k]>r[k-1] and r[k]>=r[k+1] and r[k]>-75: s.append(f'{side*o*bh:+.2f}:{float(r[k]):.1f}')
        print('  ',' '.join(s))
    k2=int(round(2*f/bh)); print('   2f line', float(F['pooled_db'][i][k2-8:k2+9].max()))
