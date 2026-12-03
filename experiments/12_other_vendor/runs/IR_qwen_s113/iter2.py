"""Iter2: iter1's physics net + graceful handling of fault harmonics that fall
outside the observable envelope-spectrum grid (5..600 Hz at 0.5 s / 1500 Hz).

What changed vs iter1 (the ONLY change)
---------------------------------------
iter1 (and v1) select, for every template harmonic, the FGRID bins inside
`1% of the line + 1 Hz`.  If a harmonic's frequency lies outside the grid
(2*BPFI = 10.830 order leaves it above ~3320 rpm; v1's 4*BSF = 9.427 order
leaves it above ~3820 rpm), the index set is empty and the constructor
raised IndexError.  Since the network is moved to other machines "unchanged
except for geometry and speed", a net that cannot even be constructed at
e.g. 3600 rpm (a standard 2-pole motor speed) is defective.

Physical fix: a line that is not inside the observable band 5..600 Hz cannot
be observed in this window and must not be keyed on; the detector degrades
to the harmonics that ARE observable:
  * IR (MAX rule, a disjunction): max over the surviving BPFI lines; if no
    line survives, the score is identically 0, i.e. "no IR detector", which
    can never win -- exactly the convention v1 itself uses for its absent
    IR branch (constant logit below TAU).
  * B and OR (v1's normalised weighted sum, a conjunction): the same
    formula restricted to the surviving harmonics, weights re-normalised by
    the sum over the surviving lines (v1 divides by the sum of the class
    weights, so the score stays in z-units at any speed).  If no line
    survives, the score is identically 0.
  * If at some (far out-of-design) rpm NO fault line of any class is
    observable, a single dummy slot is created with zero weight everywhere:
    all fault scores are 0 and only the constant Normal logit TAU can win.

At every rpm at which v1 is well defined (all template lines inside the
grid), the construction is a strict no-op: every weight of iter2 equals the
corresponding weight of v1/iter1, verified bit-exactly on the 6 cases.
All other design decisions (bandpass bank, rectification, envelope,
z-normalisation, TAU = 3, templates, max/sum rules) are unchanged from
iter1; see REASONING_iter2.md for the full argument.

Every fault frequency is taken from t2w_base.fault_orders() (bearing
geometry lives in that module, so it can be changed without touching this
file).  No data is loaded or fitted here; every weight/threshold is a
formula.
"""
import math
import numpy as np
import torch, torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      CLASSES, fault_orders, bandpass)


def templates():
    """(class, [(shaft order of the line, relative weight)]).

    B and OR: identical to v1's templates() (preserved behaviour).
    IR: a local inner-race defect makes each ball strike the defect once per
    relative passage, so the impact train in the envelope is at BPFI; the
    second BPFI harmonic is produced by the impulsive (non-linear) contact
    as the fault grows.  We key the detector on these two lines only:
      - the 1x/2x shaft lines are machine orders (present in healthy
        operation, load-related) and are therefore NOT used,
      - the BSF line, although it can appear in inner-race cases (ball-spin
        modulation as the ball rolls over the defect), is the PRIMARY
        signature of a ball fault, so it is excluded here to keep the
        classes separable.
    """
    o = fault_orders()
    return {
        "IR": [(1.0 * o["bpfi"], 1.0), (2.0 * o["bpfi"], 1.0)],
        "B":  [(2.0 * o["bsf"], 1.0), (4.0 * o["bsf"], 1.0), (1.0 * o["bsf"], 0.5)],
        "OR": [(1.0 * o["bpfo"], 1.0), (2.0 * o["bpfo"], 1.0)],
    }


class Net(torch.nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K

        # 1) bandpass bank: channel 2k = +h_k, 2k+1 = -h_k.
        #    h_k = Hamming * (sinc LP at hi - sinc LP at lo), unit L2 norm
        #    (formula of v1.bandpass); the band edges are structural
        #    resonance zones where impact energy accumulates.
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h

        # 2) sum of each (+h, -h) pair -> |y|: rectified band output, i.e. the
        #    band envelope (physical rectifier of the classic demodulator).
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0

        # 3) low-pass + decimation: AvgPool(POOL) -> envelope at FENV Hz.
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L

        # 4) envelope-spectrum magnitude: Hann-windowed cos/sin projections in
        #    NPH phases; ReLU + max over phases = |DFT| (v1 formula),
        #    DC term removed per window before the projection.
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
        # z-score of the spectrum per band (no learnable parameters):
        # each band is normalised by its own mean/std, so a line is measured
        # in "band noise standard deviations".
        self.norm = nn.LayerNorm(F, elementwise_affine=False)

        # 5) selection of the bins around each (class, harmonic) line.
        #    NEW (iter2): a harmonic whose frequency is outside the
        #    observable grid FGRID (5..600 Hz = 0.5 s window at 1500 Hz
        #    envelope rate) is not observable in this window and is excluded
        #    from the template (graceful degradation; see module docstring).
        tpl = templates()
        cls = ["IR", "B", "OR"]
        slots, hw, kept = [], {}, {}
        for c in cls:
            hwc = []
            for order, wt in tpl[c]:
                f0 = order * fr                    # line frequency at this rpm
                # window: 1% of the line frequency (rpm drift margin) + 1 Hz
                # (one grid cell) -> the true order bin is always inside,
                # for any rpm near the rated one.
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if idx.size == 0:
                    # line outside the 5..600 Hz grid (e.g. 2*BPFI above
                    # ~3320 rpm): physically unobservable here -> skip it.
                    continue
                slots.append(idx)
                hwc.append(wt)
            # v1 normalisation of the B / OR weighted sums, applied to the
            # surviving lines: divide by the sum of the class weights so the
            # score stays in z-units ("weighted mean height of the class's
            # observable harmonics") at any speed.
            hw[c] = (np.array(hwc) / np.sum(hwc)) if hwc else np.zeros(0)
            kept[c] = len(hwc)
        # If no fault line of any class is observable at this (far
        # out-of-design) speed, keep one dummy slot at the grid origin with
        # zero weight in every combination below: all fault scores are then
        # identically 0 and only the constant Normal logit TAU can win.
        if not slots:
            slots = [np.array([0])]
            kept = {"IR": 0, "B": 0, "OR": 0}
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        self.nh_ir = kept["IR"]                    # IR slots come first (cls order)
        self.nh_b = kept["B"]
        self.nh_or = kept["OR"]
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0  # one-hot, padded
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)      # max over the bins of a line

        # 6) per-class combination of the per-band line z-scores.
        #    B, OR: v1 formula -- normalised weighted sum over the surviving
        #           harmonics (soft conjunction: several lines of the same
        #           class reinforce each other; weights from templates()).
        Wb = np.zeros((2, len(slots)))
        s0 = self.nh_ir
        Wb[0, s0:s0 + self.nh_b] = hw["B"]                  # row 0 -> B
        Wb[1, s0 + self.nh_b:s0 + self.nh_b + self.nh_or] = hw["OR"]  # row 1 -> OR
        self.harm = nn.Linear(len(slots), 2, bias=False)
        #    IR: MAX over its (surviving) BPFI harmonics (a disjunction, not
        #    a normalised sum): for a small/moderate spall only the 1st BPFI
        #    line needs to rise above the noise floor to be diagnostic, while
        #    the 2nd appears later as the fault grows -- a normalised sum
        #    would dilute a strong 1st line with a quiet 2nd and could push
        #    the score below the alarm threshold.  "Any of the class
        #    signature lines is statistically significant" is the alarm rule;
        #    the same disjunction is correct when the 2nd line is simply
        #    unobservable (off-grid): the 1st line alone is the primary
        #    signature.  The max over the resonance bands is then shared
        #    with B/OR.

        # 7) logits [Normal, IR, B, OR]:
        #    Normal = TAU (v1 a-priori constant): a fault is declared when a
        #    class score exceeds TAU z-units, i.e. TAU standard deviations
        #    above the in-band noise floor of the envelope spectrum -- a
        #    fixed statistical alarm threshold, not fitted on any data.
        #    each fault logit = 1.0 * its own score (no mixing between
        #    classes, so a fault of one class can never mask another).
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3))
        bh = np.zeros(4)
        bh[0] = TAU                                   # 3.0 (imported from v1)
        Wh[1, 0] = 1.0                                # IR = IR score
        Wh[2, 1] = 1.0                                # B  = B score
        Wh[3, 2] = 1.0                                # OR = OR score
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, Wb), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                # x: (B, 1, WIN); returns (B, 4)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                     # (B, K, L)
        z = torch.relu(self.fourier(e))                  # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                                # z-scored per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)          # (B, K, #lines)
        # IR: max over its surviving BPFI lines, then best resonance band.
        #     If no BPFI line is observable at this speed (nh_ir == 0) the
        #     detector is unavailable and the score is 0 (never wins), the
        #     same convention v1 uses for its absent IR branch.
        if self.nh_ir:
            ir = g[:, :, :self.nh_ir].max(dim=2).values.max(dim=1).values
        else:
            ir = torch.zeros(B, dtype=g.dtype, device=g.device)
        # B, OR: v1 weighted sums (over surviving lines), then best band.
        so = self.harm(g).max(dim=1).values
        sc = torch.stack([ir, so[:, 0], so[:, 1]], dim=1)   # (B, 3)
        return self.head(sc)                             # (B, 4)
