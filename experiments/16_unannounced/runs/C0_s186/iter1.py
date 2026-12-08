"""iter1: v1 HandNet + inner-race (IR) and outer-race (OR) envelope templates.

v1 only had a template for the Ball class, so its IR and OR scores were
identically 0 and an inner-race fault could never beat the constant Normal
logit (TAU). This version keeps the v1 pipeline and the Ball template exactly,
and adds physics-based templates for IR and OR.

All fault frequencies come from t2w_base.fault_orders(); nothing is fitted.
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)


def slot_tol(f0):
    # Same frequency tolerance as v1: 1 % speed/slip uncertainty (the shaft
    # speed reported by the drive is nominal, rolling elements slip ~1-2 %)
    # plus 1 Hz = half the 2 Hz envelope resolution of a 0.5 s window.
    return 0.01 * f0 + 1.0


def templates():
    """class -> [(multiple of shaft speed, weight)].

    B  : unchanged from v1 (2xBSF and 4xBSF dominate for ball spin faults
         because a defective ball hits both races once per spin turn).
    IR : the defect hits the balls at BPFI; because the inner race rotates with
         the shaft, the defect passes in and out of the load zone once per
         revolution, so the impacts are amplitude-modulated by 1x shaft ->
         sidebands at BPFI +/- 1x. Weights: fundamental 1.0 (strongest line in
         the envelope spectrum), 2xBPFI 0.5 (harmonic decays), sidebands 0.25
         each (modulation depth < 1, energy split between two sidebands).
    OR : the outer race is fixed, the defect sits in the load zone, so impacts
         are uniform -> clean BPFO harmonic series without sidebands.
         Weights 1.0 / 1.0 / 0.5 mirror the B template (fundamental and first
         harmonic of similar strength for short impulses, third smaller).
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5)],
    }


# Order of the score vector (index c -> logit c+1): IR, B, OR as in v1's head.
SCORE_CLASSES = ["IR", "B", "OR"]


def ambiguous(mult, fr, others):
    """True if the slot of `mult` overlaps a shaft harmonic or a line of another
    class. Shaft harmonics (unbalance, misalignment, looseness) are present in
    every healthy machine (4x shaft is the strongest healthy envelope line
    here), so a fault line that coincides with one would raise false alarms;
    a line shared by two classes cannot tell them apart. Such lines are dropped
    from the NEW templates (IR, OR) only; B is kept exactly as in v1."""
    f0 = mult * fr
    t0 = slot_tol(f0)
    nmax = int(np.ceil(FGRID[-1] / fr)) + 1
    for n in range(1, nmax + 1):
        f1 = n * fr
        if abs(f0 - f1) <= t0 + slot_tol(f1):
            return True
    for m in others:
        f1 = m * fr
        if abs(f0 - f1) <= t0 + slot_tol(f1):
            return True
    return False


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank (same as v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)  # z-score per band

        # 5) bin selection for every (class, harmonic)
        tpl = templates()
        slots, owner, wts = [], [], []
        for c, name in enumerate(SCORE_CLASSES):
            others = [m for n2, lst in tpl.items() if n2 != name for m, _ in lst]
            for mult, wt in tpl[name]:
                if name != "B" and ambiguous(mult, fr, others):
                    continue
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= slot_tol(f0))[0]
                if len(idx) == 0:                 # line outside the envelope grid
                    continue
                slots.append(idx)
                owner.append(c)
                wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # Per-class weighted mean of the z-scores of its lines (weights normalised
        # to sum 1 within the class, as in v1), so every class score is on the
        # same z scale and is compared to the same threshold TAU.
        H = np.zeros((3, len(slots)))
        for c in range(3):
            sel = [s for s in range(len(slots)) if owner[s] == c]
            tot = sum(wts[s] for s in sel)
            for s in sel:
                H[c, s] = wts[s] / tot
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (z-score 3: a line 3 standard
        # deviations above the band's spectral floor; chance level for a
        # Gaussian floor ~1e-3 per bin). Fault logit = its class score.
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

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
