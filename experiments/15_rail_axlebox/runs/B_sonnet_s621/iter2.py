"""iter2 (iter1 + noise-floor-aware cage subtraction for OR): v1 envelope-spectrum network, re-built for the full 4 s window, with a cage-frequency (FTF) detector.

What changed w.r.t. v1 (see REASONING_iter1.md):
  * the whole 4 s window is analysed coherently (resolution 0.25 Hz) instead of eight 0.5 s chunks (2 Hz) -> FTF
    (3.4 Hz at 500 rpm, 1.4 Hz at 200 rpm) is resolvable; the spectrum grid starts below FTF and scales with rpm;
  * new template "cage": FTF, 2FTF, 3FTF. A rolling element defect is carried round by the cage and is seen by the
    load-zone accelerometer once per cage revolution -> amplitude modulation at FTF. Stationary defects (IR, OR) are
    not modulated at FTF. B logit = max(2BSF-family score, cage-family score).
  * an outer-race defect is a stationary defect: BPFO = NB*FTF, so BPFO energy that comes together with cage
    modulation is explained by a rolling element passing the outer race. OR logit = OR score - cage score.
All frequencies come from t2w_base.fault_orders().
"""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb
from t2w_base import FS, TAPS, BANDS, NPH, bandpass

WIN_DEPLOY = 192000
TAU = 3.5      # z-score threshold: healthy windows give up to ~2.4 (max over 5 bands and slot bins inflates the null mean z to ~2); a true line gives >5
NULL_Z = 2.0   # expected level of the max-over-5-bands-and-slots z-score for a spectrum with no line (measured null mean ~2 in iter1 reasoning; for exponential-like noise bins E[max of ~10 draws] ~ 2-3). Cage evidence below it is noise, not a rolling-element footprint
POOL_MAX = 32  # envelope rate >= 1500 Hz where possible, as in v1


def templates():
    o = tb.fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],   # as v1
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],                            # as v1
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],                                               # as v1
        "CAGE": [(o["ftf"], 1.0), (2 * o["ftf"], 1.0), (3 * o["ftf"], 0.5)],                          # new
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        T = WIN_DEPLOY / FS                                 # 4 s
        tpl = templates()
        o = tb.fault_orders()
        fmax = 1.05 * max(m for c in tpl.values() for m, _ in c) * fr + 3.0
        # envelope sample-rate: avg-pool factor, power of two, rate >= 2.5*fmax (Nyquist margin), at most 1500 Hz target
        pool = POOL_MAX
        while pool > 4 and FS / pool < 2.5 * fmax:
            pool //= 2
        self.pool_n = pool
        # 1) filter bank (+h/-h pairs) -> relu -> 1x1 sum = |y|
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h; w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(pool, pool)
        L = (WIN_DEPLOY - TAPS + 1) // pool
        self.L = L
        Fenv = FS / pool
        # 2) frequency grid: step df = 0.5 Hz (2 bins per 1/T=0.25Hz resolution... Hann main lobe is +-2/T=0.5 Hz) at low
        #    speed, growing proportionally to shaft speed above 500 rpm (keeps the matrix size constant); starts below FTF.
        df = 0.5 * max(1.0, fr / 8.0)
        f_lo = max(0.7 * o["ftf"] * fr, 2 * df)
        fgrid = np.arange(f_lo, fmax + 1e-9, df)
        F = len(fgrid)
        self.F = F
        tt = np.arange(L) / Fenv
        hann = np.hanning(L)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(fgrid):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.norm = nn.LayerNorm(F, eps=1e-12, elementwise_affine=False)   # v1 used eps=1e-5, which exceeds the spectrum variance (~1e-6) and shrank every z-score to ~0.02: fixed
        # 3) bin selection: +-(1% + one grid step) of each template frequency (slip / speed tolerance)
        slots, harm_w, cls = [], [], ["IR", "B", "OR", "CAGE"]
        for c in cls:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + df
                idx = np.where(np.abs(fgrid - f0) <= tol)[0]
                if len(idx) == 0:
                    idx = np.array([int(np.argmin(np.abs(fgrid - f0)))])
                slots.append(idx); hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        H = np.zeros((4, len(slots))); s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw; s += len(hw)
        self.harm = nn.Linear(len(slots), 4, bias=False)
        # 4) head: logits = [Normal=TAU, IR, max(B, CAGE), OR - CAGE]  (the max is done in forward with a ReLU identity)
        self.head = nn.Linear(4, 4)
        Wh = np.zeros((4, 4)); bh = np.zeros(4); bh[0] = TAU
        Wh[1, 0] = 1.0            # IR
        Wh[3, 2] = 1.0            # OR
        # (OR minus cage evidence above the noise floor is added in forward: relu(sC - NULL_Z))
        # B = max(sB, sC) = sC + relu(sB - sC): second stage below
        Wh[2, 3] = 1.0
        self.head_b = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
            self.head_b.weight.copy_(torch.tensor([[1.0, -1.0]], dtype=torch.float32))   # sB - sC
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        e = e / (e.mean(dim=-1, keepdim=True) + 1e-30)     # modulation depth: removes the dependence on vibration level
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).reshape(B, K, self.F)
        zs = self.norm(m)
        g = self.gather(zs).reshape(B * K, 1, -1)
        g = nn.functional.max_pool1d(g, self.S, self.S).reshape(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values                # (B, 4): IR, B, OR, CAGE (best band each)
        return sc

    def forward(self, x):
        sc = self.scores(x)
        out = self.head(sc)
        extra = torch.relu(self.head_b(sc[:, 1:4:2]))      # relu(sB - sC)
        # OR -= relu(sC - NULL_Z): a stationary outer-race line is only discounted by cage modulation that is significant
        # (a noise-level cage score of ~2 must not erase a genuine OR line of ~5).
        orpen = torch.relu(sc[:, 3:4] - NULL_Z)
        out = out + torch.cat([torch.zeros_like(out[:, :2]), extra, torch.zeros_like(out[:, :1])], dim=1)
        out = out + torch.cat([torch.zeros_like(out[:, :3]), -orpen], dim=1)
        return out
