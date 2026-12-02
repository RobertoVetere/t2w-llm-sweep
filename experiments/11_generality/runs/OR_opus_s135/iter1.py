"""iter1: v1 (t2w_base.HandNet) + outer-race (OR) detector written from bearing physics.

Same architecture and same weights as v1 for the Normal / IR / B paths (identical formulas), plus
one extra template for OR in the bin-selection / harmonic-sum layers. The OR logit is now the OR
template score instead of the constant -10.

Physics of the OR template:
  * An outer-race defect is fixed in space. Every rolling element that passes over it produces an
    impact, so the envelope of the resonance-band signal is an impulse train at BPFO * f_shaft.
  * Because the defect does not rotate, the impact strength is NOT modulated by the shaft
    (unlike IR, which rides through the load zone once per revolution and therefore has +-1x
    sidebands). Hence the template has no shaft sidebands: only BPFO and its harmonic 2xBPFO.
  * Harmonics are chosen so they do not coincide with harmonics used by other templates (or close
    physical neighbours), for any rpm (the tolerance window is 1% + 1 Hz):
       BPFO   = 3.585x : nearest other line 2xBSF=4.71x, BPFI-1=4.42x  -> well separated
       2xBPFO = 7.170x : 3xBSF = 7.07x is only 0.1x away (BSF odd harmonic, weak for ball faults
                         because a spalled ball hits both races -> mostly even harmonics); to stay
                         robust it gets half weight, the unique fundamental dominates.
       3xBPFO = 10.75x : collides with 2xBPFI = 10.83x (0.08x) -> excluded, it would make an IR
                         fault light up OR.
  * Weights: fundamental 1.0, 2xBPFO 0.5 (normalised to sum 1 like v1), so the OR score is a
    weighted mean of z-scores and is directly comparable to the same a-priori threshold TAU=3
    used by v1 for IR and B (Normal logit = TAU).
All frequencies come from t2w_base.fault_orders(); nothing is hard-coded.
"""
import numpy as np
import torch, torch.nn as nn

from t2w_base import (fault_orders, templates as base_templates, bandpass,
                      FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)


def templates():
    """v1 templates (IR, B) unchanged + OR template from bearing kinematics."""
    o = fault_orders()
    t = dict(base_templates())
    # OR: impulse train at BPFO, unmodulated (fixed defect) -> fundamental + 2nd harmonic only.
    # 2xBPFO at half weight (possible proximity to 3xBSF), 3xBPFO excluded (collides with 2xBPFI).
    t["OR"] = [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)]
    return t


CLS_T = ["IR", "B", "OR"]      # template classes, logit index = position + 1


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, pairs +h / -h (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (identical to v1)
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score of envelope spectrum
        # 5) bin selection: for every (class, harmonic) S one-hot slots within the speed tolerance
        tpl = templates()
        slots, harm_w = [], []
        for c in CLS_T:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0            # 1% speed/slip uncertainty + 1 Hz grid step (v1)
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of harmonic z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        nc = len(CLS_T)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) logits: Normal = constant TAU (a fault must exceed a 3-sigma envelope line to win);
        #    each fault logit = its template score, same scale for IR, B and OR.
        self.head = nn.Linear(nc, 4)
        Wh = np.zeros((4, nc)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(nc):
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelopes
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)   # |spectrum|
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
