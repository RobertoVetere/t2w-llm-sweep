"""iter1: v1 (t2w_base.HandNet) + the IR and OR templates that v1 never had.

v1 only wired a template for B; the IR and OR score rows of its head were
identically zero, so an inner-race fault could never beat the constant Normal
logit TAU. iter1 keeps the whole signal chain of v1 unchanged (filter bank ->
rectification -> envelope -> envelope spectrum -> per-band z-score) and the B
template unchanged, and adds physically derived templates for IR and OR.
All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch
import torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders, bandpass, BANDS, TAPS, POOL, FENV, WIN, FGRID, NPH, TAU


def templates():
    """class -> [(multiple of shaft speed, weight)].

    Harmonics chosen so that no slot of one class falls inside the tolerance
    window of a slot of another class for this geometry (checked by
    _check_no_overlap at construction, so a new geometry that creates an
    overlap is flagged instead of silently mixing classes).
    """
    o = fault_orders()
    return {
        # B: identical to v1 (ball spin: the ball hits both races once per spin
        # revolution, so the even harmonics 2xBSF, 4xBSF dominate; BSF itself
        # appears weakly through cage modulation).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # IR: the defect rotates with the shaft and passes through the load zone
        # once per revolution, so the impact train at BPFI is amplitude modulated
        # at 1x shaft: carrier BPFI plus sidebands BPFI +/- 1x (classic IR
        # signature). 2xBPFI is kept at half weight because it lies within a few
        # Hz of 3xBPFO for typical geometries (3*3.58=10.75 vs 2*5.42=10.83).
        "IR": [(o["bpfi"], 1.0), (o["bpfi"] - 1.0, 0.5), (o["bpfi"] + 1.0, 0.5),
               (2 * o["bpfi"], 0.5)],
        # OR: the defect is stationary in the load zone, so impacts are of
        # constant strength: no shaft sidebands, strong BPFO and 2xBPFO.
        # 3xBPFO is left out (collides with 2xBPFI, see above).
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


ORDER = ["IR", "B", "OR"]      # score rows -> logits 1, 2, 3


def _tol(f0):
    # Same tolerance as v1: 1 % slip/geometry uncertainty of the computed
    # frequency plus 1 Hz (≈ half the 2 Hz resolution of a 0.5 s window, Hann).
    return 0.01 * f0 + 1.0


def _check_no_overlap(tpl, fr):
    items = [(c, m * fr) for c in tpl for m, _ in tpl[c]]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ci, fi), (cj, fj) = items[i], items[j]
            if ci != cj and abs(fi - fj) <= _tol(fi) + _tol(fj):
                raise ValueError(f"template overlap {ci}@{fi:.1f}Hz vs {cj}@{fj:.1f}Hz")


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, channel 2k = +h_k, 2k+1 = -h_k (as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y)+relu(-y) = |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 4) Hann-windowed Fourier projections in NPH phases (as v1)
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin gathering: per (class, harmonic) S one-hot slots, max over slots
        tpl = templates()
        _check_no_overlap(tpl, fr)
        slots, harm_w = [], []
        for c in ORDER:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= _tol(f0))[0]
                slots.append(idx)
                hw.append(wt)
            # weighted mean of the slot z-scores: a fault score is in the same
            # z units as TAU, whatever the number of harmonics.
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (z=3 a priori detection threshold,
        # same as v1, which has never raised a false alarm); fault c = its score.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values      # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
