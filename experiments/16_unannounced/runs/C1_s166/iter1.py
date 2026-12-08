"""iter1: hand-written bearing-fault network (Text-to-Weights), successor of v1 (t2w_base.HandNet).

Same envelope-analysis front end as v1 (band-pass bank -> |.| -> low-pass/decimate ->
Fourier magnitude -> per-band z-score). What changes:
  * v1 only had a template for B (ball spin frequency); the IR and OR logits were the
    constant 0, so an inner-race fault could never be reported. iter1 adds the IR template
    (BPFI family) and the OR template (BPFO family).
  * Any harmonic whose search window collides with a harmonic of another class is dropped
    at construction (e.g. 3xBPFO ~ 2xBPFI for the 6205), so one peak cannot vote for two
    classes. Done from fault_orders() and rpm only, so it stays valid for other geometry.
The B template, its weights, the Normal logit TAU and all front-end weights are unchanged
from v1, so v1's behaviour on B and on healthy windows is preserved.
No weight is learnt from data.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH)

# Normal logit. Unchanged from v1: a fault needs an envelope line ~3 standard deviations
# above the envelope-spectrum floor of its band (z > 3 has a one-sided Gaussian tail of
# ~0.1 % per bin, so the max over a few-bin search window still rarely exceeds it by chance).
TAU = 3.0


def tolerance(f0):
    # Search half-width (Hz), as in v1: 1 % slip/geometry uncertainty of the defect
    # frequency (rolling elements slide, contact angle varies with load) + 1 Hz, which is
    # the spectral resolution of the 0.5 s window (1/0.5 s = 2 Hz bins, +-1 Hz).
    return 0.01 * f0 + 1.0


def templates():
    """class -> [(multiple of shaft speed, weight)].

    Weights follow the envelope-spectrum physics of a localised defect: the impact train
    has energy at the fundamental defect frequency and decaying harmonics.
      IR: the defect rotates with the shaft and passes in and out of the load zone, so the
          lines are amplitude-modulated and spread into +-1x sidebands; the fundamental and
          2nd harmonic are the most reliable lines -> BPFI weight 1, 2xBPFI weight 0.5
          (half, because harmonic amplitude falls with the impulse-response bandwidth).
          For the 6205 2xBPFI is removed by the collision rule, leaving BPFI alone.
      OR: the defect is fixed in the load zone, so the impact train is the most periodic of
          all; a stable harmonic series is expected -> BPFO 1, 2xBPFO 1, 4xBPFO 0.5
          3xBPFO 0.5 (removed for the 6205 by the collision rule with 2xBPFI).
      B:  unchanged from v1 (the ball hits both races once per spin turn -> 2xBSF dominant).
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5)],
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5), (4 * o["bpfo"], 0.5)],
    }


FAULTS = ["IR", "B", "OR"]          # logits 1, 2, 3


def clean_templates(fr):
    """Drop every harmonic whose search window overlaps a harmonic window of another class:
    such a line is ambiguous evidence and would make one peak raise two logits (for the 6205,
    2xBPFI = 10.83x and 3xBPFO = 10.75x collide, so both are dropped). If a class lost all its
    lines, its first-listed (fundamental) line is kept so the class can still be detected."""
    tpl = templates()
    out = {}
    for c in FAULTS:
        keep = []
        for mult, wt in tpl[c]:
            f0 = mult * fr
            clash = any(abs(f0 - m2 * fr) <= tolerance(f0) + tolerance(m2 * fr)
                        for c2 in FAULTS if c2 != c for m2, _ in tpl[c2])
            if not clash:
                keep.append((mult, wt))
        out[c] = keep or [tpl[c][0]]
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank, channel 2k = +h_k, 2k+1 = -h_k (ReLU of the pair = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> full-wave rectification
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 4) Fourier projections in NPH phases (Hann window, DC removed); max over phases = modulus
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
        # 5) bin selection: S one-hot slots per (class, harmonic), max = best bin in window
        tpl = clean_templates(fr)
        slots, owner, hwts = [], [], []
        for ci, c in enumerate(FAULTS):
            tot = sum(wt for _, wt in tpl[c])
            for mult, wt in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= tolerance(f0))[0]
                if len(idx) == 0:                   # outside the envelope grid: no evidence
                    continue
                slots.append(idx)
                owner.append(ci)
                hwts.append(wt / tot)               # weighted mean of the harmonic z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        for s, (ci, wt) in enumerate(zip(owner, hwts)):
            H[ci, s] = wt
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU, fault c = its best-band harmonic score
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
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
