import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
def zspec(i):
    net=tb.HandNet(float(rpm[i]))
    x=torch.tensor(X[i:i+1,None,:])
    with torch.no_grad():
        yv=torch.relu(net.fb(x)); e=net.pool(net.absum(yv)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),tb.NPH,tb.NPH).view(B,K,net.F)
        zs=net.norm(m)
    return zs[0].numpy()
for i in range(8):
    zs=zspec(i); fr=rpm[i]/60
    print(f"#{i} y={y[i]} fr={fr:.2f} BSF={o['bsf']*fr:.1f} FTF={o['ftf']*fr:.1f} BPFO={o['bpfo']*fr:.1f}")
    for k in range(2):
        top=np.argsort(zs[k])[::-1][:12]
        print("  band",k, " ".join(f"{tb.FGRID[j]:.0f}({tb.FGRID[j]/fr:.2f}x):{zs[k][j]:.1f}" for j in top))
