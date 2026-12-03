"""Extract the TRUE in-network z values (LayerNorm with eps) at the 8 comb-line
slots for all 6 windows, from the actual Net layers. Documentation only."""
import torch, numpy as np
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
yname = {0: "Normal", 1: "IR"}

line_names = ["BPFI", "2BPFI", "BPFI-1x", "2BSF", "4BSF", "BSF", "BPFO", "2BPFO"]

def g_of(net, i):
    with torch.no_grad():
        xt = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
        z = torch.relu(net.fourier(net.pool(net.absum(torch.relu(net.fb(xt))))))
        B, Kc, _ = z.shape
        m = torch.nn.functional.max_pool1d(z.view(B*Kc, 1, -1), tb.NPH, tb.NPH).view(B, Kc, net.F)
        zs = net.norm(m)
        g = net.gather(zs).view(B*Kc, 1, -1)
        g = net.slotmax(g).view(B, Kc, net.nh)
    return g[0].numpy()   # (K, 8)

print("TRUE in-network slot z (per band 0..4, lines as listed)")
for i in range(len(X)):
    net = Net(int(rpm[i]))
    g = g_of(net, i)
    print(f"\nw{i} true={yname[y[i]]} rpm={int(rpm[i])}")
    for k in range(5):
        print(f"  band {k}: " + "  ".join(f"{v:6.2f}" for v in g[k]))
    # rule summaries per IR line
    ir = g[:, :3]
    mx = ir.max(axis=0)
    second = np.sort(ir, axis=0)[:, -2]
    print("  max-over-bands per IR line:     " + " ".join(f"{v:6.2f}" for v in mx))
    print("  2nd-highest per IR line:        " + " ".join(f"{v:6.2f}" for v in second))
    print(f"  => IR score (2nd-highest rule): {second.max():.3f} | (max rule): {mx.max():.3f}")
    # B / OR
    hb = np.array([1.0, 1.0, 0.5]) / 2.5
    bo = np.array([1.0, 1.0]) / 2.0
    B = (hb * g[:, 3:6]).sum(axis=1).max()
    OR = (bo * g[:, 6:8]).sum(axis=1).max()
    print(f"  => B: {B:.3f}  OR: {OR:.3f}")
