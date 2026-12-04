import numpy as np, torch, importlib, sys; MOD=importlib.import_module(sys.argv[1])
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=MOD.Net(500)
with torch.no_grad():
    x=X[:1].float(); e=n.pool(torch.abs(n.fb(x))); e=e-e.mean(-1,keepdim=True)
    E=torch.fft.rfft(e*n.hann).abs(); fl=E[:,:,n.flo:n.fhi+1].median(-1,keepdim=True).values
    g=(E/fl)[:,:,n.gidx].max(-1).values
print(np.round(g[0].numpy(),1))
# pure noise null
torch.manual_seed(0)
for rpm in [200,500,1000,2000]:
    n=MOD.Net(rpm)
    with torch.no_grad(): s=n.scores(torch.randn(40,1,192000)*0.01)
    print(rpm, s.max(0).values.numpy().round(2), s.mean(0).numpy().round(2), (s>np.log(3)).float().mean().item())
