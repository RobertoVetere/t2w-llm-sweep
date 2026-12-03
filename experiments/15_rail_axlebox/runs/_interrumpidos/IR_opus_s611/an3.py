import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    net=iter1.Net(float(rpm[i]))
    x=torch.tensor(X[i:i+1])
    out,sc=net(x,return_scores=True)
    bits=net.line_bits(x)[0].numpy()
    print(i,y[i],np.round(out.numpy(),2), 'pred',out.argmax(1).item())
    print('   bits per band (IR lines|B lines|OR lines):'); 
    for k in range(5): print('   ',np.round(bits[k],1))
# scale invariance & other rpm
net=iter1.Net(500.)
print(net(torch.tensor(X[:1])*100), net(torch.tensor(X[:1])*1e-3))
for r in [200,1000,2000]: n=iter1.Net(r); print(r, n.tol_idx.shape, n.noise_idx.shape)
