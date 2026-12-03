"""iter1 = v1 (t2w_base.HandNet) + the missing inner-race (IR) detector.

What changed and why
--------------------
v1 never classifies IR: its IR logit is pinned to -10 because the IR template was
removed.  Analysis of the missed window (see REASONING_iter1.md) shows the classic
inner-race signature is present in v1's own envelope spectrum: a strong line at
BPFI (z ~ 7-8 in the 1000-3000 and 3000-6000 Hz carrier bands) plus an elevated
first harmonic (2 x BPFI), while all 5 healthy windows show z <= 0.31 at those
orders.  So the fix is only to add the IR template and wire its score into the
IR logit:

    IR: [(1 x BPFI, 1.0), (2 x BPFI, 1.0)]

i.e. the same "fault line + first harmonic" rule v1 already applies to the outer
race [(1 x BPFO, 1.0), (2 x BPFO, 1.0)].  Both an inner- and outer-race defect
produce an impact train at a fixed contact frequency; the difference is purely
geometrical (BPFI vs BPFO from fault_orders()), so one template rule serves both.
The 1 x shaft sidebands (BPFI +/- fr) are deliberately NOT required: their depth
is set by the amplitude modulation of the impact train, which depends on where
the fault sits relative to the load zone (here they are only z ~ 0.2-0.6), so
they are not a robust decision feature, while the line + harmonics are invariant.

Everything else is identical to v1 by construction: filter bank, rectification,
pooling, Fourier magnitudes, per-band z-scoring, the B and OR detectors, and the
Normal threshold TAU = 3.  Therefore B/OR/Normal behaviour is preserved without
re-deriving it.  No weight is fitted: all are formulas (FIR bandpass taps,
Fourier basis, one-hot bin selection, normalized harmonic weights) and the only
threshold is the a-priori 3-sigma level TAU.  All fault frequencies come from
t2w_base.fault_orders(), so the bearing geometry can change without touching
this file.
"""
import numpy as np
import torch, torch.nn as nn

# Shared, geometry-independent pipeline constants of the deployed v1 pipeline
# (sampling, window, filter length, bands, envelope grid, phase count) imported
# so iter1 stays numerically identical to v1 except for the added IR template.
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, bandpass,
                      fault_orders)

# Fault-declaration threshold, a-priori (same as v1): after the per-band z-score
# (LayerNorm), the height of a healthy envelope-spectrum line is ~ unit-variance
# Gaussian (Hann averaging of independent noise), so TAU = 3 sigma means a single
# inspected line exceeds it with probability ~ 0.13 %; we only inspect O(1)
# physically predicted lines per class (no all-band scanning), so the per-window
# false-alarm probability stays low.  v1 ran at this level without a single
# false alarm, and it is unit-free (machine- and speed-independent).
TAU = 3.0


class Net(torch.nn.Module):
    """Envelope-spectrum bearing monitor with Normal / IR / B / OR logits."""

    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                 # shaft (rotation) frequency in Hz
        o = fault_orders()              # geometry -> fault orders, from t2w_base
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k.
        #    h_k = Hamming-windowed (sinc LPF(hi) - sinc LPF(lo)), i.e. a zero-phase
        #    FIR bandpass, energy-normalized (unit L2 gain) so every band presents
        #    the same white-noise gain and the z-scores are comparable across bands.
        #    Taps are reversed because torch Conv1d computes cross-correlation.
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum = rectification: relu(+h*x) + relu(-h*x) = |h*x|,
        #    i.e. full-wave rectified envelope of each band (the demodulated signal).
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimate: 32 samples per bin at 48 kHz = 1 ms, so the
        #    envelope runs at FENV = 1500 Hz (its 0.5-s Fourier grid covers 0-600 Hz).
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projection in NPH = 8 phases with a Hann window,
        #    DC term removed (de-DC'd against the Hann window itself) and scaled by
        #    1/sum(hann) so the magnitude of a sine at a grid frequency is ~ 1.
        #    The 8-phase max (later) approximates the complex magnitude within
        #    cos(pi/8) = 0.924.  Weights are exact cosine values, not fitted.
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
        # per-band z-score of the envelope spectrum (no learnable affine part):
        # healthy line heights ~ N(0, 1) after this, which is what makes TAU
        # machine- and speed-independent.
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin selection.  Templates = (class, [(shaft order, weight)]).
        #    IR: inner-race impacts occur once per ball pass at BPFI; the 1st
        #        harmonic 2*BPFI confirms an impact signature (v1 rule for OR).
        #    B:  ball-spin BSF with 2nd/4th harmonics and fundamental (v1 rule,
        #        kept unchanged so ball behaviour is preserved).
        #    OR: outer-race impacts at BPFO + 1st harmonic (v1 rule, unchanged).
        #    All frequencies are order * fr with the orders from fault_orders().
        tpl = {
            "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 1.0)],
            "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
            "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
        }
        order = ["IR", "B", "OR"]
        # Slot = every grid bin within the tolerance of the line.
        # Tolerance = 1 % of the line frequency + 1 Hz (one grid step): covers
        # the rpm drift across the 0.5-s window and the 1 Hz grid, nothing more.
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            # harmonic weights normalized to sum to 1: equal weight on the line
            # and its 1st harmonic (same impact event, same evidence); B keeps
            # v1's 1:1:0.5 split (fundamental carries less energy than the
            # harmonics in the bandpass envelope) exactly as in v1.
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        # one-hot selection: output slot (s, q) = z of the q-th bin of harmonic s
        # (short slots are padded by repeating their last bin; the max over the
        # slot is unaffected by the repetition).
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        # max over the bins of each tolerance window (per harmonic, per band).
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) per-class score = weighted sum of its harmonic slot-maxes.
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):            # rows IR, B, OR
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) head: Normal = constant TAU (healthy = "no line above 3 sigma");
        #    each fault logit = its score.  No other weights or offsets.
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
        # weights are written from formulas, not learned
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):     # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))               # (B, K, L) envelope at 1500 Hz
        z = torch.relu(self.fourier(e))            # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)   # magnitudes
        zs = self.norm(m)                          # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)    # max inside each tolerance window
        sc = self.harm(g)                          # (B, K, 3) scores per band
        sc = sc.max(dim=1).values                  # best band per class
        out = self.head(sc)                        # (B, 4) = [Normal, IR, B, OR]
        return (out, sc) if return_scores else out
