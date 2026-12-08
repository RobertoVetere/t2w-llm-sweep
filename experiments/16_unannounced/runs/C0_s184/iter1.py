"""iter1: hand-written bearing diagnosis network (Text-to-Weights), successor of v1.

Change from v1: v1 only had a detector for B (ball) faults; the IR and OR score rows
were identically zero, so an inner-race fault could never beat the constant Normal
logit TAU. iter1 adds envelope-spectrum templates for IR and OR, derived from the
bearing kinematics in t2w_base.fault_orders(). The signal chain (band-pass bank ->
rectification -> envelope -> Fourier modulus -> z-score per band) is unchanged.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)

CLASSES = ["Normal", "IR", "B", "OR"]
FAULT_CLASSES = ["IR", "B", "OR"]          # score row c -> logit c+1


def templates():
    """(class -> [(multiple of shaft speed, weight)]).

    Harmonics are chosen so that no two classes look at the same envelope line
    (within the +-(1 % + 1 Hz) slot tolerance):
      * 3xBPFO (10.75x) collides with 2xBPFI (10.83x), so OR skips 3xBPFO.
      * IR sidebands BPFI-1x (4.42x) / BPFI+1x (6.42x) are >0.29x away from
        2xBSF (4.71x) and 2xBPFO (7.17x).
    """
    o = fault_orders()
    return {
        # IR: the defect rotates with the shaft, so it passes through the load zone
        # once per revolution: BPFI is amplitude-modulated at 1x and shows shaft
        # sidebands. Fundamental is the most reliable line (weight 1), 2nd harmonic
        # and the two 1x sidebands are supporting evidence (weight 0.5 / 0.25 each).
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
        # B: unchanged from v1 (a ball spins and hits both races: even BSF harmonics
        # dominate; fundamental weaker).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # OR: the defect is fixed in the load zone, so impacts are not modulated:
        # clean BPFO line with harmonics. 3xBPFO omitted (overlaps 2xBPFI), 4xBPFO
        # used instead with lower weight because higher harmonics decay.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (4 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (ReLU of the pair = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) sum of pairs -> full-wave rectification
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases (max over phases = modulus)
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score per band
        # 5) bin selection: each (class, harmonic) gets S one-hot slots covering
        #    +-(1 % + 1 Hz): 1 % covers speed slip/rpm reading error, 1 Hz is the
        #    envelope-spectrum resolution (FGRID step) plus Hann main-lobe spread.
        tpl = templates()
        slots, owner, wts = [], [], []
        for c, name in enumerate(FAULT_CLASSES):
            for mult, wt in tpl[name]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0]
                if len(idx) == 0:          # harmonic outside the 5-600 Hz grid
                    continue               # (other machine / speed): drop it
                slots.append(idx); owner.append(c); wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) per-class score = weighted mean of harmonic z-scores (weights normalised
        #    to sum 1 per class, so every class score is on the same z scale and is
        #    compared with the same TAU).
        H = np.zeros((3, len(slots)))
        for s, (c, wt) in enumerate(zip(owner, wts)):
            H[c, s] = wt
        H /= np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = constant TAU (z = 3: a weighted mean of z-scores of
        #    unrelated bins essentially never reaches 3 on noise); fault c = score c.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
