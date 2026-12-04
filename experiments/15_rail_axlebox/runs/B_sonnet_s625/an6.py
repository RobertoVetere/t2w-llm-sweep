import numpy as np, torch, iter1
import t2w_base as tb
d=np.load('cases.npz');X=torch.tensor(d['X']);rpm=d['rpm']
n=iter1.Net(int(rpm[0])); o=tb.fault_orders(); fr=rpm[0]/60
f=np.fft.rfftfreq(n.NFFT,1/tb.FENV)
with torch.no_grad():
  for i in range(6):
    e=n.pool(n.absum(torch.relu(n.fb(X[i:i+1])))); e=e-e.mean(-1,keepdim=True)
    sp=torch.fft.rfft(e*n.win,n=n.NFFT).abs()[0].numpy()
    out=[]
    for k in range(5):
      med=np.median(sp[k][n.ref_idx.numpy()])
      def pk(order,tol=0.02):
        f0=order*fr; m=np.abs(f-f0)<=tol*f0+0.5; return sp[k][m].max()/med
      out.append([round(pk(o['bpfo']),1),round(pk(o['bpfo']+o['ftf'],0.005),1),round(pk(o['bpfo']-o['ftf'],0.005),1),round(pk(1.0,.01),1),round(pk(o['bpfo']+1,.005),1),round(pk(o['bpfo']-1,.005),1)])
    print(i,out)
