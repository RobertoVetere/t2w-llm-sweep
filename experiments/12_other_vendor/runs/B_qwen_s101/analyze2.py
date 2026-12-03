import numpy as np, torch
from t2w_base import HandNet, fault_orders, FGRID, BANDS, FS, WIN, TAPS, POOL, NPH

cases = np.load("cases.npz")
X = cases["X"]; y = cases["y"]; rpm = cases["rpm"]
o = fault_orders()

def env_mods(net, x):
    with torch.no_grad():
        yv = torch.relu(net.fb(x))
        e = net.pool(net.absum(yv))
        z = torch.relu(net.fourier(e))
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, NPH, NPH).view(B, K, net.F)
        zs = net.norm(m)
    return m, zs

lines = []
def p(*a):
    lines.append(" ".join(str(v) for v in a))

p("fault orders:", {k: round(v, 4) for k, v in o.items()})
order_names = ["BPFO", "2BPFO", "BPFI", "BSF", "2BSF", "3BSF", "4BSF", "5BSF", "FTF", "2FTF", "3FTF", "1x", "2x", "3x", "4x"]
orders = [o["bpfo"], 2*o["bpfo"], o["bpfi"], o["bsf"], 2*o["bsf"], 3*o["bsf"], 4*o["bsf"], 5*o["bsf"], o["ftf"], 2*o["ftf"], 3*o["ftf"], 1.0, 2.0, 3.0, 4.0]
for i in range(len(X)):
    r = int(round(float(rpm[i])))
    net = HandNet(r)
    fr = r / 60.0
    x = torch.tensor(X[i][None, None, :], dtype=torch.float32)
    out, sc = net(x, return_scores=True)
    m, zs = env_mods(net, x)
    p(f"\n===== case {i}: true={int(y[i])} rpm={r} fr={fr:.3f}  logits N/IR/B/OR = "
      f"{out[0,0]:.2f}/{out[0,1]:.2f}/{out[0,2]:.2f}/{out[0,3]:.2f}  sc={sc[0].numpy()}")
    for k, (lo, hi) in enumerate(BANDS):
        top = np.argsort(m[0, k].numpy())[::-1][:10]
        tstr = ", ".join(f"{FGRID[j]:.0f}Hz({FGRID[j]/fr:.2f}x)={m[0,k,j]:.4f}" for j in top)
        p(f"  band {k} {lo}-{hi}Hz  top-mod: {tstr}")
    for k in range(3):
        s = []
        for nm, ordv in zip(order_names, orders):
            f = ordv * fr
            j = int(round(f - 5.0))
            if 0 <= j < net.F:
                s.append(f"{nm}({f:.1f}) z={zs[0,k,j]:.2f}")
        p(f"  band {k} z: " + " | ".join(s))

open("analysis_out.txt", "w").write("\n".join(lines))
print("\n".join(lines)[:200])
print("... saved", len(lines), "lines")
