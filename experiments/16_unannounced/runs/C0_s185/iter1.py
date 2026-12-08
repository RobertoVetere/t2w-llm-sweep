"""iter1: hand-written bearing-diagnosis network (Text-to-Weights), successor of v1.

Change versus v1 (see REASONING_iter1.md): v1 only had an envelope-spectrum template for
the ball fault (B). The IR and OR score rows of its harmonic layer were all zero, so an
inner-race fault could never beat the constant Normal logit -> the field miss.
iter1 keeps the B template, bands, filters, envelope, z-score and threshold of v1 exactly,
and adds templates for IR (BPFI, 2xBPFI and the 1x-shaft sidebands of BPFI) and OR
(BPFO, 2xBPFO). All frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)

CLASSES = ["Normal", "IR", "B", "OR"]
FAULTS = ["IR", "B", "OR"]          # order of the harmonic-score outputs


def templates():
    """(class -> [(multiple of shaft speed, weight)]).

    Physics:
    - IR: a defect on the inner race is struck BPFI times per shaft turn; it rotates with the
      shaft through the load zone, so the impact train is amplitude-modulated at 1x shaft ->
      envelope lines at BPFI and sidebands BPFI +/- 1x. Weights: fundamental 1.0, second
      harmonic 0.5 (harmonics decay because the impacts are not ideal deltas), each sideband
      0.5 (modulation depth below 100 %, so sidebands are weaker than the carrier).
      3xBPFI and higher are not used: they leave the 600 Hz grid at high speed and 2xBPFI is
      kept away from 3xBPFO (see below).
    - OR: the outer race is stationary, so the impact train at BPFO is NOT modulated by the
      shaft; template = BPFO (1.0) and 2xBPFO (0.5). 3xBPFO is excluded on purpose: with the
      6205 geometry 3xBPFO = 10.75x and 2xBPFI = 10.83x are only ~0.08x apart, which is inside
      the bin tolerance, so including both would let one fault vote for the other.
    - B: unchanged from v1 (2xBSF and 4xBSF dominate because a ball spall hits both races per
      spin; BSF with half weight).
    Every weight is normalised to sum 1 per class, so a class score is a weighted mean of
    z-scores and is compared to the same a-priori TAU as in v1.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.5), (o["bpfi"] + 1.0, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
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
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (same as v1)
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
        # 5) bin selection: tolerance 1 % of the line (slip / speed uncertainty, as v1)
        #    plus 1 Hz (grid spacing)
        tpl = templates()
        slots, harm_w, owner = [], [], []
        for c in FAULTS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                 # line outside the envelope grid: skip it
                    continue
                slots.append(idx)
                owner.append(FAULTS.index(c))
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) per-class weighted mean of the slot z-scores
        H = np.zeros((len(FAULTS), len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), len(FAULTS), bias=False)
        # 7) logits: Normal = constant TAU (z=3, a-priori 3-sigma rule, unchanged from v1);
        #    each fault logit = its score, so a fault wins only when its mean z exceeds 3.
        self.head = nn.Linear(len(FAULTS), 4)
        Wh = np.zeros((4, len(FAULTS))); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(len(FAULTS)):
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
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
