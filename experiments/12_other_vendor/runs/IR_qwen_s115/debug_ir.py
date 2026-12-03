import torch, numpy as np
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz"); X = d["X"]
x = torch.tensor(X[0:1], dtype=torch.float32).unsqueeze(1)
net = Net(1750)
with torch.no_grad():
    y = torch.relu(net.fb(x))
    e = net.pool(net.absum(y))
    z = torch.relu(net.fourier(e))
    B, Kc, _ = z.shape
    m = torch.nn.functional.max_pool1d(z.view(B*Kc, 1, -1), tb.NPH, tb.NPH).view(B, Kc, net.F)
    zs = net.norm(m)
    g = net.gather(zs).view(B*Kc, 1, -1)
    g = net.slotmax(g).view(B, Kc, net.nh)
print("g (K=5 bands x 8 lines), lines: bpfi, 2bpfi, bpfi-1, 2bsf, 4bsf, bsf, bpfo, 2bpfo")
print(np.round(g.numpy(), 3))
print("\nS =", net.S, " nh =", net.nh)
print("slot idx per line (f0, len):")
o = tb.fault_orders()
fr = 1750/60
lines = [o["bpfi"], 2*o["bpfi"], o["bpfi"]-1.0, 2*o["bsf"], 4*o["bsf"], o["bsf"], o["bpfo"], 2*o["bpfo"]]
for mult in lines:
    f0 = mult*fr
    tol = 0.01*f0+1.0
    idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
    print(f"  order {mult:.4f} f0={f0:.2f} Hz -> {len(idx)} bins")
gir = g[:, :, :3].permute(0, 2, 1)
ir = net.corr2(gir.reshape(B*3, net.K)).view(B, 3, 1)
print("\ncorr2 per IR line (expect 2nd-highest over bands):")
print(ir.squeeze().numpy())
print("max over lines:", ir.squeeze().max(dim=1).values.numpy())
