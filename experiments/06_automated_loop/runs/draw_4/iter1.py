"""iter1 — hand-written bearing-fault network (Text-to-Weights), revision of v1.

Same front end as v1 (band-pass bank -> rectification -> envelope at 1500 Hz ->
Fourier magnitude -> per-band z-score of the envelope spectrum). Changes:

1. Ball-fault template rebuilt from the ball-defect mechanism:
   a spalled ball strikes inner and outer race once per spin revolution each
   -> impacts at 2*BSF; the ball is carried by the cage through the load zone
   once per cage revolution -> the impact train is amplitude-modulated at FTF.
   Envelope therefore shows FTF and its harmonics, 2*BSF and 2*BSF +/- FTF.
   The BSF fundamental is dropped: it is only produced by defect asymmetry and,
   for this geometry, sits on top of the inner-race sideband BPFI - 3x.
2. Any template line whose tolerance window overlaps a low shaft harmonic
   (unbalance / misalignment / coupling lines, present in healthy machines) or a
   line of another fault class is discarded automatically, so the rule survives
   a change of bearing geometry.
3. Decision threshold per class from a significance argument instead of a
   single constant: the class score is a weighted mean of z-scores; a 3-sigma
   test on that mean has threshold 3 / sqrt(n_eff), n_eff = (sum w)^2 / sum w^2.
   Normal logit = 0, fault logit = score - threshold.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH

Z_SIGMA = 3.0      # one-sided 3-sigma significance for a single spectral line (same as v1's TAU)
N_SHAFT_H = 6      # shaft harmonics 1x..6x treated as "healthy-machine" lines to stay clear of


def tol_hz(f0):
    # v1 tolerance: 1 % for speed / slip uncertainty + 1 Hz for the grid
    # (0.5 s window -> 2 Hz resolution, so +/-1 Hz covers the bin that holds the line)
    return 0.01 * f0 + 1.0


def templates():
    """(class -> [(order, weight)]); orders only from fault_orders()."""
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        # inner race: impact rate BPFI, its 3rd harmonic (2nd collides with 3*BPFO),
        # and +/-1x sidebands from the defect rotating with the shaft through the load zone
        "IR": [(bpfi, 1.0), (3 * bpfi, 1.0), (bpfi - 1, 0.5), (bpfi + 1, 0.5)],
        # ball: 2*BSF impact rate and cage modulation (see module docstring).
        # Carriers (2*BSF, FTF) weight 1; secondary harmonics / sidebands weight 0.5,
        # as in v1 (a sideband carries at most half of the modulated energy).
        "B": [(2 * bsf, 1.0), (ftf, 1.0), (2 * ftf, 0.5), (3 * ftf, 0.5),
              (2 * bsf - ftf, 0.5), (2 * bsf + ftf, 0.5)],
        # outer race: stationary defect, no modulation -> BPFO and 2*BPFO
        "OR": [(bpfo, 1.0), (2 * bpfo, 1.0)],
    }


def clean_templates(fr):
    """Drop lines that are ambiguous at this speed: overlapping a shaft harmonic
    (kx, k=1..N_SHAFT_H) or a weight-1 line of a different class."""
    tpl = templates()
    main = [(c, m * fr) for c, lst in tpl.items() for m, w in lst if w >= 1.0]
    out = {}
    for c, lst in tpl.items():
        keep = []
        for m, w in lst:
            f0 = m * fr
            clash = any(abs(f0 - k * fr) <= tol_hz(f0) + tol_hz(k * fr) for k in range(1, N_SHAFT_H + 1))
            clash |= any(c2 != c and abs(f0 - f2) <= tol_hz(f0) + tol_hz(f2) for c2, f2 in main)
            if not clash and FGRID[0] <= f0 <= FGRID[-1]:
                keep.append((m, w))
        out[c] = keep
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank, channel 2k = +h_k, 2k+1 = -h_k (ReLU pair -> |y|)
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
        # 3) low-pass + decimate -> envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 4) Hann-windowed Fourier projections at NPH phases (max over phases ~ magnitude)
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()   # remove DC leakage
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score of envelope spectrum
        # 5) bin gathering around each template line, max inside the tolerance window
        tpl = clean_templates(fr)
        self.classes = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in self.classes:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= tol_hz(f0))[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw, dtype=float))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) class score = weighted MEAN of line z-scores (weights normalised to sum 1)
        H = np.zeros((3, len(slots)))
        s = 0
        thr = np.zeros(3)
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw / hw.sum()
            s += len(hw)
            # Under "no fault" each line z has unit variance (LayerNorm). The weighted
            # mean of n lines has variance sum(w^2)/(sum w)^2 = 1/n_eff, so the same
            # 3-sigma test v1 used for one line becomes Z_SIGMA/sqrt(n_eff) on the mean.
            n_eff = hw.sum() ** 2 / (hw ** 2).sum()
            thr[c] = Z_SIGMA / math.sqrt(n_eff)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = 0 (null hypothesis); fault c = score_c - threshold_c,
        #    so a fault wins only if its evidence is significant, and the most
        #    significant fault wins among several.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        for c in range(3):
            Wh[c + 1, c] = 1.0
            bh[c + 1] = -thr[c]
        self.thresholds = dict(zip(self.classes, thr.tolist()))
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
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
