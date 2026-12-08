"""iter1: hand-written bearing-fault network (Text-to-Weights), successor of v1.

Same signal chain as v1 (t2w_base.HandNet): band-pass filter bank -> rectification ->
envelope at 1500 Hz -> envelope spectrum (Fourier modulus) -> per-band z-score ->
gather bins around fault frequencies -> weighted sum over harmonics -> best band -> logits.

Changes with respect to v1 (see REASONING_iter1.md):
  * v1 only had a template for B; IR and OR logits were constant 0, so an IR fault could
    never be reported. iter1 adds an IR template and an OR template.
  * A template "harmonic" may now be a *family* of lines (carrier and its shaft-rate
    sidebands) whose bins are pooled together with a max: inner-race defects rotate with
    the shaft, pass through the load zone once per revolution, and so their impacts are
    amplitude-modulated at 1x shaft. Energy then appears at BPFI and/or BPFI +- fr.
All fault frequencies come from t2w_base.fault_orders(); nothing is fitted to data.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU, CLASSES,
                      fault_orders, bandpass)

# Fault classes scored by the template stage, in logit order after Normal.
FAULTS = ["IR", "B", "OR"]


def templates():
    """class -> list of (list of shaft-order line positions pooled by max, weight).

    Weights are relative evidence; each class's weights are normalised to sum 1 so that a
    class score is a weighted mean of z-scores and is directly comparable with TAU
    (a mean z of TAU means "every expected line stands TAU sigma above the spectrum").
    """
    o = fault_orders()
    return {
        # IR: BPFI with its +-1x shaft sidebands (load-zone modulation, shaft-synchronous
        # defect) pooled as one line, plus 2xBPFI. Both weight 1: the impact train of a
        # localized defect has comparable envelope energy at its first two harmonics.
        # Sidebands are only attached to the fundamental: around 2xBPFI they would come
        # within the 1 % + 1 Hz tolerance of integer shaft harmonics (10x/12x), which are
        # present in healthy machines (4x shaft is the strongest line in the healthy
        # windows), and would create false IR evidence.
        # 3xBPFI is not used: 3*BPFI*fr exceeds ~450 Hz at 1700-1800 rpm, where the
        # envelope low-pass (AvgPool of 32 samples, first null at 1500 Hz, -3 dB near
        # 660 Hz) and the impulse decay already attenuate it.
        "IR": [([o["bpfi"], o["bpfi"] - 1.0, o["bpfi"] + 1.0], 1.0),
               ([2 * o["bpfi"]], 1.0)],
        # B: unchanged from v1 (ball spin: the defect strikes both races once per BSF
        # revolution, so 2xBSF dominates; BSF itself at half weight).
        "B":  [([2 * o["bsf"]], 1.0), ([4 * o["bsf"]], 1.0), ([o["bsf"]], 0.5)],
        # OR: stationary defect, impacts at BPFO without shaft modulation; BPFO and
        # 2xBPFO with equal weight. 3xBPFO (10.75x) is deliberately excluded: it lies within
        # the matching tolerance of 2xBPFI (10.83x) and would make IR and OR share a line.
        "OR": [([o["bpfo"]], 1.0), ([2 * o["bpfo"]], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections in NPH phases, Hann window, DC removed (identical to v1)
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
        # 5) bin selection: each slot = union of bins around every line of its family.
        # Tolerance 1 % of the line + 1 Hz, as in v1: 1 % covers slip / contact-angle
        # uncertainty of the kinematic formulas, 1 Hz the grid step / Hann main lobe.
        tpl = templates()
        slots, owner, wts = [], [], []
        for c, name in enumerate(FAULTS):
            for lines, wt in tpl[name]:
                idx = set()
                for mult in lines:
                    f0 = mult * fr
                    tol = 0.01 * f0 + 1.0
                    idx |= set(np.where(np.abs(FGRID - f0) <= tol)[0].tolist())
                slots.append(sorted(idx))
                owner.append(c)
                wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # harmonic weights normalised per class (weighted mean of z-scores)
        H = np.zeros((len(FAULTS), len(slots)))
        for s, (c, wt) in enumerate(zip(owner, wts)):
            H[c, s] = wt
        H = H / H.sum(axis=1, keepdims=True)
        self.harm = nn.Linear(len(slots), len(FAULTS), bias=False)
        # 6) logits: Normal = constant TAU (a fault wins only if its mean z exceeds TAU,
        # i.e. the expected lines are > 3 sigma above the envelope spectrum; v1's prior).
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
