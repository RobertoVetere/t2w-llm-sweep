"""Diagnostic v4 (fixed2): exact torch internals of t2w_base.HandNet; candidate templates."""
import numpy as np
import torch, torch.nn as nn
import sys
sys.path.insert(0, ".")
import t2w_base as tb
from t2w_base import fault_orders, FGRID, NPH

o = fault_orders()
data = np.load("cases.npz")
X = data["X"].astype(np.float32)
y = data["y"]
rpms = data["rpm"]

QS = {  # label -> order (multiple of shaft)
    "BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"],
    "BPFI": o["bpfi"], "3BPFI": 3 * o["bpfi"], "BPFI-1": o["bpfi"] - 1, "BPFI+1": o["bpfi"] + 1,
    "FTF": o["ftf"], "FTF+BSF": o["ftf"] + o["bsf"],
    "BSF": o["bsf"], "2BSF": 2 * o["bsf"], "4BSF": 4 * o["bsf"],
    "1x": 1.0, "2x": 2.0,
}

def run(n, rpm):
    net = tb.HandNet(float(rpm))
    with torch.no_grad():
        xb = torch.tensor(X[n:n+1], dtype=torch.float32).unsqueeze(1)
        yv = torch.relu(net.fb(xb))
        e = net.pool(net.absum(yv))
        z = torch.relu(net.fourier(e))
        B_, K, _ = z.shape
        m = z.view(B_ * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B_, K, net.F)
        zs = net.norm(m)
    return zs[0].numpy()

BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]

out = []
def p(*a):
    out.append(" ".join(str(x) for x in a))

def zidx(zs, lab, fr, k):
    return float(zs[k, int(np.argmin(np.abs(FGRID - QS[lab] * fr)))])

def tpscore(zs, fr, tpl):
    ws = np.array([w for _, w in tpl]); ws = ws / ws.sum()
    return max(sum(w * zidx(zs, lab, fr, k) for (lab, _), w in zip(tpl, ws)) for k in range(len(BANDS)))

p("== exact torch per-band LayerNorm z at candidate bins ==")
DATA = []
for n in range(6):
    zs = run(n, rpms[n])
    fr = rpms[n] / 60.0
    DATA.append((zs, fr))
    p(f"\nw{n} true={'B' if y[n]==2 else 'N'} rpm={rpms[n]:.0f}")
    for k, (lo, hi) in enumerate(BANDS):
        row = "  ".join(f"{lab}={zidx(zs, lab, fr, k):6.2f}" for lab in
                        ["FTF", "FTF+BSF", "BSF", "2BSF", "4BSF",
                         "BPFO", "2BPFO", "BPFI", "3BPFI", "BPFI-1", "BPFI+1", "1x", "2x"])
        p(f"  {lo:5d}-{hi:5d} maxz={zs[k].max():6.2f}  {row}")

p("\n== candidate B templates: score = max_bands sum(w_k * z_bin_k) ==")
T = 3.0
cands = {
    "v1 (2BSF,4BSF,BSF; .4,.4,.2)": ([("2BSF", 0.4), ("4BSF", 0.4), ("BSF", 0.2)]),
    "A (FTF,FTF+BSF,2BSF; 1,.5,.5)": ([("FTF", 1.0), ("FTF+BSF", 0.5), ("2BSF", 0.5)]),
    "B (FTF,FTF+BSF,2BSF; 2,.5,.5)": ([("FTF", 2.0), ("FTF+BSF", 0.5), ("2BSF", 0.5)]),
    "C (FTF,FTF+BSF,2BSF,BSF; 1,.5,.5,.5)": ([("FTF", 1.0), ("FTF+BSF", 0.5), ("2BSF", 0.5), ("BSF", 0.5)]),
}
for name, tpl in cands.items():
    p(f"\ncandidate {name}")
    for n, (zs, fr) in enumerate(DATA):
        sc = tpscore(zs, fr, tpl)
        p(f"  w{n}({'B' if y[n]==2 else 'N'}) B-score={sc:6.2f}  {'PASS' if sc > T else '----'}")

p("\n== max-over-bins variant (FTF, FTF+BSF, 2BSF) ==")
for n, (zs, fr) in enumerate(DATA):
    s = max(zidx(zs, lab, fr, k) for k in range(len(BANDS))
            for lab in ["FTF", "FTF+BSF", "2BSF"])
    p(f"  w{n}({'B' if y[n]==2 else 'N'}) max-bin={s:6.2f}")

p("\n== IR / OR scores (v1 templates) ==")
IR = [("BPFI", 1.0), ("3BPFI", 1.0), ("BPFI-1", 0.5, ), ("BPFI+1", 0.5)]
OR = [("BPFO", 1.0), ("2BPFO", 1.0)]
for name, tpl in [("IR", IR), ("OR", OR)]:
    for n, (zs, fr) in enumerate(DATA):
        p(f"  {name} w{n}({'B' if y[n]==2 else 'N'}) score={tpscore(zs, fr, tpl):6.2f}")

with open("diag4_out.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
