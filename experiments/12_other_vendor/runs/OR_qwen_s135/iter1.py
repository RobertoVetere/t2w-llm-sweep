"""iter1: v1 (t2w_base.HandNet) + an outer-race (OR) detector.

Only functional change vs v1:
  * a third fault score channel is added, whose template is BPFO and its 2nd and
    3rd harmonics (all orders from t2w_base.fault_orders());
  * the OR logit, which in v1 was the constant -10 (so OR could never win), is
    now that score: OR is declared iff the z-scored envelope spectrum shows a
    peak above TAU at the BPFO harmonics, exactly like the IR and B detectors.
The Normal / IR / B paths keep the exact weights and slot order of v1, so v1's
behaviour on IR and B (the classes for which no data exist here) is preserved.

Physical argument for the OR template (see REASONING_iter1.md for details):
  An outer-race defect is stationary in the housing frame and the accelerometer
  is fixed to the housing. Every rolling element strikes the defect once per
  ball-circuit, so the vibration envelope is a periodic impulse train at BPFO
  (ball-pass frequency of the outer race): its spectrum has a peak at BPFO and
  at the harmonics 2*BPFO, 3*BPFO (the fundamental is strongest, higher
  harmonics decay, hence the 0.5 weight on the 3rd). Unlike an inner-race
  defect, the OR defect does not revolve at shaft speed, so there are no
  1x-shaft sidebands.
  The harmonics were chosen not to collide with the IR/B slots: 3*BPFO
  (10.75 orders) is closest to 2*BPFI (10.83 orders, NOT used by the IR
  template, which uses 1x and 3x BPFI) and to 4xBSF (9.43 orders).
  FTF sidebands (BPFO +/- FTF) are deliberately NOT included: BPFO+FTF
  = 3.98 orders lies only ~0.5 Hz away from 4x-shaft (4.00 orders) at nominal
  speed - a tone seen in the healthy baseline - so a sideband slot would risk
  false alarms for negligible detection gain (FTF modulation is weak for a
  housing-mounted accelerometer on a ball bearing).

All weights and thresholds come from formulas or physical arguments (commented
next to each); nothing is fitted to data, and no case statistics enter the
construction.
"""
import numpy as np
import torch, torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """[(multiple of shaft speed, weight)] per fault class.

    Every order below is read from t2w_base.fault_orders() so the geometry can
    be changed without touching this file. Weights: carrier harmonics 1.0,
    sidebands / weaker harmonics 0.5 (envelope amplitudes decay with order).
    """
    o = fault_orders()
    return {
        # inner race: defect revolves with the shaft -> impacts at BPFI with
        # 1x-shaft sidebands (BPFI-1, BPFI+1); 3rd harmonic used (2*BPFI would
        # overlap the OR region ~3*BPFO, so it is skipped, as in v1)
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # ball: impacts follow the ball spin -> 2xBSF and 4xBSF carriers, 1xBSF
        # weaker (v1's choice, unchanged)
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # outer race (NEW in iter1): stationary defect in housing frame ->
        # impulse train at BPFO, harmonics 2x and 3x, no shaft sidebands
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    """v1 architecture (band-pass filter bank -> rectification -> low-pass ->
    8-phase Fourier of the envelope -> per-band z-score -> gather of template
    bins -> weighted harmonic sum -> max over bands -> head) with a 4th
    template channel for BPFO added."""

    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                       # shaft frequency (Hz)
        self.K = K
        # 1) band-pass filter bank: channel 2k = +h_k, 2k+1 = -h_k
        #    (a +/- pair so that step 2 recovers |y| = envelope)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]        # torch conv1d is cross-correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope sampled at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections at NPH phases with Hann window, no DC term:
        #    max over phases of ReLU(projection) ~= magnitude of each bin
        tt = np.arange(L) / (FS / POOL)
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
        # 5) per-band z-score of the envelope spectrum (parameter-free LayerNorm)
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 6) slot selection: one slot per (class, harmonic) = bins of FGRID
        #    within tol = 1% of the frequency + 1 Hz. 1 Hz = one bin of the
        #    1 Hz grid; the 1% covers rpm uncertainty and grid rounding.
        tpl = templates()
        cls_order = ['IR', 'B', 'OR']         # OR appended after the v1 slots
        slots, harm_w = [], []
        for c in cls_order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                if not (FGRID[0] <= f0 <= FGRID[-1]):
                    # harmonic outside the 5..600 Hz envelope grid at this
                    # speed: not resolvable by the front end, so it is left
                    # out of the template (weights are renormalized below)
                    continue
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            if len(hw) == 0:
                # no resolvable harmonic for this class at this speed: keep one
                # inert slot (weight 0, pointing at the first bin) so the class
                # score is exactly 0 -> the class cannot fire at this speed
                slots.append(np.array([0], dtype=int))
                hw = [0.0]
            # weights normalized to sum to 1 -> the class score is the weighted
            # mean of its (resolvable) harmonic z-values (v1's convention)
            harm_w.append(np.array(hw) / max(float(np.sum(hw)), 1e-12))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # repeat to pad
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 7) harmonic sum: rows 0,1 = IR, B (identical to v1), row 2 = OR (NEW)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in zip([0, 1, 2], harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 8) head: Normal logit = TAU = 3.0, the a-priori 3-sigma alarm
        #    threshold on the z-scored envelope (v1's value, kept). Fault
        #    logits = their own scores, so class k wins iff score_k > TAU
        #    (and beats any other score). v1 set the OR row to 0/-10 (OR could
        #    never win); iter1 wires the OR score through with weight 1.0.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                           # 3-sigma threshold, set a priori
        for c in range(3):
            Wh[c + 1, c] = 1.0                # identity: fault logit = score
        Wh[3, 2] = 1.0                        # NEW: OR logit = BPFO score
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
        sc = self.harm(g)                               # (B, K, 3): IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
