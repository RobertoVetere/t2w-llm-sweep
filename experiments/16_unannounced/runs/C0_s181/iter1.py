"""iter1: bearing-fault network written from physics (Text-to-Weights), no data fitting.

Change with respect to v1 (t2w_base.HandNet):
  v1 only had a template for the ball fault (B). Its IR and OR logits were the constant 0,
  so an inner-race fault could never beat the Normal logit (TAU = 3) -> the field miss.
  iter1 adds envelope-spectrum templates for IR and OR built from the same bearing
  kinematics (t2w_base.fault_orders()). The B template, the filter bank, the envelope,
  the z-score normalisation, the bin tolerance, TAU and the Normal logit are unchanged,
  so v1's B scores (and its behaviour on healthy windows) are reproduced exactly.

Architecture (standard PyTorch layers only), same as v1:
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> Conv1d 1x1 (|y|) -> AvgPool (envelope, 1500 Hz)
  -> Linear Fourier in 8 phases -> ReLU -> MaxPool (modulus) -> LayerNorm (z-score per band)
  -> Linear gather of bins around each characteristic frequency -> MaxPool
  -> Linear weighted mean of harmonics per class -> max over bands -> logits [Normal, IR, B, OR]
"""
import numpy as np
import torch
import torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID,
                      NPH, TAU, CLASSES)

FAULT_CLASSES = ["IR", "B", "OR"]      # order of the score vector (logit index = position + 1)


def templates():
    """Per class: list of (multiple of shaft speed, weight). Weights are normalised to sum 1
    inside each class, so a class score is a weighted mean of z-scores and is directly
    comparable with the a-priori detection threshold TAU (z = 3).

    Chosen lines must not coincide (within the bin tolerance 1 % + 1 Hz) with a line of another
    class, otherwise one defect would vote for two classes. Checked for the 6205 geometry:
    3xBPFO (10.755x) falls on 2xBPFI (10.83x), so 3xBPFO is left out of the OR template.
    """
    o = fault_orders()
    return {
        # Inner race: the defect rotates with the shaft and passes through the load zone once
        # per revolution, so the impact train at BPFI is amplitude-modulated at 1x shaft speed:
        # the envelope spectrum shows BPFI, its harmonic, and sidebands BPFI +/- 1x.
        # BPFI itself carries most of the evidence (weight 1); 2xBPFI is usually weaker (0.5);
        # each sideband carries part of the modulated energy (0.25 each, together = 2xBPFI).
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
        # Ball: identical to v1 (preserved by construction).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # Outer race: the defect is fixed in the load zone, so every ball pass gives an impact of
        # nearly the same amplitude: a clean, unmodulated train at BPFO with strong harmonics.
        # BPFO and 2xBPFO weight 1; 4xBPFO weight 0.5 (higher harmonics decay with the finite
        # impulse width). 3xBPFO omitted: it overlaps 2xBPFI (see docstring).
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (4 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                         # shaft frequency (Hz)
        self.K = K
        # 1) band-pass bank: channel 2k = +h_k, 2k+1 = -h_k (resonance bands excited by impacts)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+y) + ReLU(-y) = |y| (rectification of the envelope detector)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass and decimation: envelope sampled at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases (max over phases ~ modulus), DC removed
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
        # z-score of the envelope spectrum per band: scale-free, so thresholds transfer between
        # machines with different gains
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin gather: for each (class, line) S one-hot slots covering f0 +/- tol
        tpl = templates()
        slots, harm_w = [], []
        for c in FAULT_CLASSES:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                # tolerance: 1 % for slip / speed uncertainty and rolling-element slip,
                # + 1 Hz for the grid step (same as v1)
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                # line outside the 5-600 Hz grid: nearest bin
                    idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean -> score in z units
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating a bin
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)            # strongest bin within tolerance
        nc = len(FAULT_CLASSES)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) logits: Normal = constant TAU (z = 3, a 3-sigma line above the envelope-spectrum
        # floor); each fault logit = its template score, so a fault wins only if its weighted
        # line evidence exceeds 3 sigma, and the largest evidence decides the fault type.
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelope per band
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3) = IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
