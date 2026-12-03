"""Rule check for iter1.py (final): forbidden substrings + interface + no hard-coded
bearing frequencies + geometry-change test. Separate script."""
src = open("iter1.py").read()
banned = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
          "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
          "np.load", "torch.load", "open(", "cases.npz", "pickle"]
bad = [b for b in banned if b in src]
print("forbidden tokens found:", bad if bad else "NONE")

import numpy as np, torch, iter1, t2w_base as tb
print("fault_orders imported from t2w_base:", iter1.fault_orders is tb.fault_orders)
n = iter1.Net(1730)
with torch.no_grad():
    out = n(torch.randn(3, 1, 24000))
print("Net(1730)(3x1x24000) ->", tuple(out.shape), out.dtype)

for pat in ["5.415", "156.", "3.584", "2.356", "0.398", "103.", "67.", "135.", "271.", "312."]:
    if pat in src:
        print("  !! possible hard-coded frequency literal:", pat)
print("literal scan done (no output above = clean)")

# geometry-change test: patch the base geometry, the IR slot must follow fault_orders()
saved = (tb.DBALL, tb.DPITCH, tb.NB, tb.ANG)
tb.DBALL, tb.DPITCH, tb.NB, tb.ANG = 0.4, 1.8, 11, 0.1     # fictitious bearing
o2 = tb.fault_orders()
n2 = iter1.Net(1730)
fr = 1730 / 60.0
f0_new = o2["bpfi"] * fr
G = n2.gather.weight.numpy()
cols = sorted({int(r.argmax()) for r in G[: n2.S]})          # IR slot = group 0
print(f"fictitious geometry: bpfi={o2['bpfi']:.4f} ({f0_new:.1f} Hz) -> IR slot Hz: {cols}")
tb.DBALL, tb.DPITCH, tb.NB, tb.ANG = saved
print("geometry restored, bpfi =", round(tb.fault_orders()["bpfi"], 4))
