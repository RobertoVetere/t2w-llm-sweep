"""iter1: HandNet v1 + the missing inner-race (IR) and outer-race (OR) detectors.

Root cause of the field miss: in v1 only the ball (B) template was wired; the IR and
OR rows of the harmonic matrix were all zeros, so an IR fault could never beat the
constant Normal logit (TAU). This version keeps v1's signal chain and the B detector
bit-for-bit and adds IR and OR templates built from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, BANDS, TAPS, POOL, FENV, WIN, FGRID,
                      NPH, TAU)

FAULTS = ["IR", "B", "OR"]          # logit rows 1..3


def templates():
    """(class -> [(multiple of shaft speed, weight)]).

    Harmonics are chosen so that no slot of one class falls inside the +-(1 % + 1 Hz)
    tolerance of a slot of another class (checked for the 6205 geometry: nearest
    pair is BPFI-1x = 4.415 vs 2xBSF = 4.713, 0.3 orders ~ 9 Hz apart).
    """
    o = fault_orders()
    return {
        # Inner race: the defect rotates with the shaft, so impacts repeat at BPFI and
        # are amplitude-modulated once per revolution as the defect passes the load
        # zone -> sidebands at BPFI +- 1x. The carrier is the primary evidence
        # (weight 1); each sideband is secondary (weight 0.5). 2xBPFI is NOT used:
        # it coincides with 3xBPFO (10.83 vs 10.755 orders, ~2 Hz apart at 1750 rpm),
        # which would make IR and OR indistinguishable at that slot.
        "IR": [(o["bpfi"], 1.0), (o["bpfi"] - 1.0, 0.5), (o["bpfi"] + 1.0, 0.5)],
        # Ball: unchanged from v1 (spin of a defective ball hits both races -> 2xBSF
        # dominant; BSF itself weak).
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # Outer race: stationary defect in the load zone, no modulation -> clean
        # harmonic series at BPFO, 2xBPFO with equal weight. 3xBPFO is skipped for
        # the same overlap reason as 2xBPFI above.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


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
            h = bandpass(lo, hi)[::-1]            # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y|  (rectification for the envelope)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope sampled at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases (max over phases ~ modulus)
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()   # remove DC leak
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        # z-score of the envelope spectrum per band (scale-free across machines)
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin selection: each (class, harmonic) gets S one-hot slots covering the
        #    tolerance +-(1 % of f0 + 1 Hz): 1 % covers slip / contact-angle drift of
        #    the real characteristic frequencies, 1 Hz is the 2 Hz bin resolution of a
        #    0.5 s Hann window halved.
        tpl = templates()
        slots, harm_w = [], []
        for c in FAULTS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                   # outside the 5-600 Hz grid
                    idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])
                    wt = 0.0                         # carries no evidence
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / max(np.sum(hw), 1e-12))  # weighted mean of z
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) per-class score = weighted mean of the harmonic peak z-scores
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = constant TAU (3 sigma of a Gaussian envelope spectrum,
        #    fixed a priori in v1); each fault logit = its score, so a fault wins only
        #    if its harmonic evidence exceeds 3 sigma on average.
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelopes
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
