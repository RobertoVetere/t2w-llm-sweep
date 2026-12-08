import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(tb.fault_orders())
for i in range(5):
    net=tb.HandNet(float(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yv=torch.relu(net.fb(x)); e=net.pool(net.absum(yv)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(net.K,1,-1),8,8).view(1,net.K,net.F)
        zs=net.norm(m); g=net.slotmax(net.gather(zs).view(net.K,1,-1)).view(1,net.K,net.nh)
        out,sc=net(x,True)
    print(i,R[i],np.round(sc.numpy(),2),'max z per band',np.round(zs.max(-1).values.numpy(),1))
    print('  slots (bands x 9):'); print(np.round(g[0].numpy(),1))
    # top peaks in band 1
    zz=zs[0,1].numpy(); top=np.argsort(zz)[-5:]; print('  band1 top',tb.FGRID[top],np.round(zz[top],1), 'fr',R[i]/60)
