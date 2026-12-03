import numpy as np, torch
from t2w_base import HandNet, fault_orders, FGRID, BANDS, FS, WIN, TAPS, POOL, NPH

cases = np.load("cases.npz")
X = cases["X"]; y = cases["y"]; rpm = cases["rpm"]
o = fault_orders()
print("fault orders:", {k: round(v, 4) for k, v in o.items()})

def env_mods(net, x):
    """Replicate net internals in torch, return (module amplitudes (B,K,F), zs (B,K,F))."""
    with torch.no_grad():
        yv = torch.relu(net.fb(x))
        e = net.pool(net.absum(yv))            # (B,K,L)
        z = torch.relu(net.fourier(e))         # (B,K,F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, NPH, NPH).view(B, K, net.F)
        zs = net.norm(m)
    return m, zs

freqs = {}
for i in range(len(X)):
    r = int(round(float(rpm[i])))
    net = HandNet(r)
    fr = r / 60.0
    x = torch.tensor(X[i][None, None, :], dtype=torch.float32)
    out, sc = net(x, return_scores=True)
    m, zs = env_mods(net, x)
    print(f"\n===== case {i}: true={int(y[i])} rpm={r} fr={fr:.3f}  logits N/IR/B/OR = "
          f"{out[0,0]:.2f}/{out[0,1]:.2f}/{out[0,2]:.2f}/{out[0,3]:.2f}  sc={sc[0].numpy()}")
    order_names = ["BPFO", "2BPFO", "BPFI", "BSF", "2BSF", "3BSF", "4BSF", "FTF", "2FTF", "1x", "2x"]
    orders = [o["bpfo"], 2*o["bpfo"], o["bpfi"], o["bsf"], 2*o["bsf"], 3*o["bsf"], 4*o["bsf"], o["ftf"], 2*o["ftf"], 1.0, 2.0]
    for k, (lo, hi) in enumerate(BANDS):
        top = np.argsort(m[0, k].numpy())[::-1][:6]
        tstr = ", ".join(f"{FGRID[j]:.0f}Hz({FGRID[j]/fr:.2f}x)={m[0,k,j]:.3f}" for j in top)
        print(f"  band {k} {lo}-{hi}Hz  top-mod: {tstr}")
    # z at key orders in band 0,1,2
    for k in range(3):
        s = []
        for nm, ordv in zip(order_names, orders):
            f = ordv * fr
            j = int(round(f - 5.0))
            if 0 <= j < net.F:
                s.append(f"{nm}({f:.1f}Hz) z={zs[0,k,j]:.2f}")
        print(f"  band {k} z: " + " | ".join(s))

# raw spectrum peaks
print("\n--- raw amplitude spectrum, top peaks 10..22000 Hz ---")
for i in range(len(X)):
    r = int(round(float(rpm[i]))); fr = r/60.0
    sp = np.abs(np.fft.rfft(X[i] * np.hanning(len(X[i]))))
    f = np.fft.rfftfreq(len(X[i]), 1/FS)
    sel = (f > 10) & (f < 22000)
    idx = np.argsort(sp[sel])[::-1][:8]
    print(f"case {i} (true={int(y[i])}): " + ", ".join(f"{f[sel][j]:.1f}Hz({f[sel][j]/fr:.2f}x)={sp[sel][j]:.2e}" for j in idx))
