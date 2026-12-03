import sys, numpy as np, torch, time
sys.path.insert(0,'/tmp/wsp15/B_opus_s623'); import iter1
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz')
X=torch.tensor(d['X']); net=iter1.Net(500)
t=time.time()
with torch.no_grad():
    out=net(X); s=net.family_scores(X)
print('time',time.time()-t)
for i in range(6):
    print(i,d['y'][i],out[i].numpy().round(2),out[i].argmax().item())
    for n,v in s.items(): print('   ',n,v[i].numpy().round(2))
