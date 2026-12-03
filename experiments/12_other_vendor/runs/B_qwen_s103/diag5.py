"""Diagnostic v5: recover exact torch pre-LayerNorm spectra m, then evaluate the
'noise-floor ratio' metric m / mean(masked bins) for all template bins.
Analysis-only."""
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

QS = {"BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "3BPFI": 3 * o["bpfi"],
      "BPFI-1": o["bpfi"] - 1, "BPFI+1": o["bpfi"] + 1, "FTF": o["ftf"],
      "FTF+BSF": o["ftf"] + o["bsf"], "BSF": o["bsf"], "2BSF": 2 * o["bsf"],
      "4BSF": 4 * o["bsf"], "1x": 1.0, "2x": 2.0}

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
    # invert LayerNorm: zs = (m - mu)/sigma  ->  m = zs*sigma + mu (population stats)
    mu = m.mean(-1, keepdim=True)
    sd = m.std(-1, keepdim=True)
    mrec = zs * sd + mu
    return mrec[0].numpy(), m[0].numpy()

BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
F = len(FGRID)

def mask_bins(fr, tol=2.0):
    excl = set()
    orders = [float(k) for k in range(1, 21) if k * fr < FGRID[-1]]           # shaft orders
    orders += [o["bpfi"], 3 * o["bpfi"], o["bpfi"] - 1, o["bpfi"] + 1,              # IR
               o["ftf"], o["ftf"] + o["bsf"], 2 * o["bsf"],                        # B
               o["bpfo"], 2 * o["bpfo"]]                                           # OR
    for q in orders:
        f0 = q * fr
        if f0 < FGRID[0]:
            continue
        idx = np.where(np.abs(FGRID - f0) <= max(tol, 0.01 * f0 + 1.0))[0]
        excl.update(int(i) for i in idx)
    m = np.ones(F, bool)
    for i in excl:
        m[i] = False
    return m

out = []
def p(*a):
    out.append(" ".join(str(x) for x in a))

p("== ratio metric r = m_bin / mean(m over masked bins)  (torch-exact m) ==")
DATA = []
for n in range(6):
    mrec, mraw = run(n, rpms[n])
    fr = rpms[n] / 60.0
    mask = mask_bins(fr)
    DATA.append((mrec, mask, fr))
    p(f"\nw{n} true={'B' if y[n]==2 else 'N'} rpm={rpms[n]:.0f}  n_masked={int(mask.sum())}")
    for k in range(len(BANDS)):
        ref = mrec[k][mask].mean()
        vals = []
        for lab in ["FTF", "FTF+BSF", "2BSF", "BSF", "4BSF", "BPFO", "2BPFO", "BPFI", "3BPFI",
                    "BPFI-1", "BPFI+1"]:
            i = int(np.argmin(np.abs(FGRID - QS[lab] * fr)))
            vals.append(f"{lab}={mrec[k, i] / ref:5.2f}")
        p(f"  {BANDS[k][0]:5d}-{BANDS[k][1]:5d}  " + "  ".join(vals))

p("\n== class scores: max over bands of weighted sum of ratios; TAU=3.0 ==")
TPL = {
    "B1": (["FTF", "FTF+BSF", "2BSF"], [1.0, 0.5, 0.5]),
    "B2": (["FTF", "FTF+BSF", "2BSF"], [2.0, 0.5, 0.5]),
    "B3": (["FTF", "FTF+BSF", "2BSF", "BSF"], [2.0, 0.5, 0.5, 0.5]),
    "Bmax": (["FTF", "FTF+BSF", "2BSF"], [1.0, 1.0, 1.0]),  # max over bins
    "IR": (["BPFI", "3BPFI", "BPFI-1", "BPFI+1"], [1.0, 1.0, 0.5, 0.5]),
    "OR": (["BPFO", "2BPFO"], [1.0, 1.0]),
}
for name, (labs, ws) in TPL.items():
    ws = np.array(ws) / sum(ws)
    p(f"\n{name}  weights={list(np.round(ws, 3))}")
    for n, (mrec, mask, fr) in enumerate(DATA):
        sc = []
        for k in range(len(BANDS)):
            ref = mrec[k][mask].mean()
            rr = [mrec[k, int(np.argmin(np.abs(FGRID - QS[lab] * fr)))] / ref for lab in labs]
            sc.append(max(rr) if name == "Bmax" else float(np.dot(ws, rr)))
        s = max(sc)
        p(f"  w{n}({'B' if y[n]==2 else 'N'}) score={s:6.2f}  {'PASS' if s > 3.0 else '----'}")

# also: best band per window for B2, and the single best bin ratio anywhere in the fault window
p("\n== context: largest ratio over ALL bins (excluding mask) per band ==")
for n, (mrec, mask, fr) in enumerate(DATA):
    for k in range(len(BANDS)):
        ref = mrec[k][mask].mean()
        r = mrec[k][~mask] / ref
        i = int(np.argmax(r))
        j = int(np.where(~mask)[0][i])
        p(f"  w{n}{'(B)' if y[n]==2 else '(N)'} band{k+1}: max ratio={r[i]:5.2f} at {FGRID[j]:6.1f} Hz")

with open("diag5_out.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
