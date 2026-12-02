"""iter2: iter1 (v1 + outer-race detector) with the OR harmonics chosen by an explicit, geometry-
independent rule that keeps them away from integer shaft harmonics and from inner-race / ball lines.

What is new with respect to iter1 (the Normal / IR / B paths are formula-for-formula v1):
  * Observation on the 5 healthy windows of this machine: the envelope spectrum carries
    non-bearing lines at integer multiples of the shaft speed (4x shaft reaches z = 4-5 in the
    3-6 kHz band, i.e. ABOVE the TAU = 3 alarm level; 8x reaches z ~ 2). These lines come from
    the rotor / coupling (looseness, misalignment, the drive), not from the bearing, and they
    are present on a healthy machine. On this bearing no OR line falls on them, but on another
    geometry (the network will be moved unchanged except for geometry and speed) a BPFO harmonic
    that falls on an integer shaft order would turn a healthy machine into an OR alarm.
  * Therefore the OR template is now produced by a rule instead of a fixed list:
      candidates h * BPFO, h = 1..4, amplitude prior 1/h (envelope of a train of short impacts:
      harmonic content decays roughly as 1/h after the AvgPool low-pass and impact width; gives
      exactly iter1's weights 1 and 0.5 for h = 1, 2);
      a candidate is rejected if, within its search window (+ one grid bin, see below), there is
        (a) an integer shaft harmonic n * f_shaft (healthy rotor lines, observed above TAU), or
        (b) a line that an inner-race or ball fault produces strongly: k * BPFI (k = 1..3) and the
            IR template's +-1x sidebands, or the ball family BSF, 2/4/6 x BSF (a spalled ball hits
            both races once per spin -> even BSF harmonics dominate). This generalises iter1's
            hand exclusion of 3xBPFO (collides with 2xBPFI);
        (c) the window leaves the envelope-spectrum grid;
      the first two surviving candidates form the template (two lines, like iter1).
    For the SKF 6205 geometry at any CWRU speed (1730-1797 rpm) the rule selects BPFO and 2xBPFO
    with weights 1 and 0.5, i.e. exactly iter1: outputs on the 6 cases are unchanged.
  * If no candidate survives, the OR line cannot be told apart from rotor or other-fault lines at
    this resolution; the OR logit then stays at a constant that never wins (v1 behaviour: no
    false alarms) instead of raising alarms on rotor harmonics.
All frequencies come from t2w_base.fault_orders(); nothing is hard-coded.
"""
import numpy as np
import torch, torch.nn as nn

from t2w_base import (fault_orders, templates as base_templates, bandpass,
                      FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)

N_CAND = 4        # BPFO harmonics considered; above 4x the 1/h prior makes them too weak to matter
N_KEEP = 2        # lines per template, as in iter1 (fundamental + one confirmation line)
GUARD = FGRID[1] - FGRID[0]   # one envelope-grid bin (1 Hz): a nuisance line whose centre is one
                              # bin outside the window still leaks ~0.85 of its peak into the edge
                              # bin (Hann main lobe), so the window is widened by one bin for the test


def tol_hz(f0):
    """Search half-width used by v1: 1% (speed / rolling-element slip) + 1 Hz grid step."""
    return 0.01 * f0 + 1.0


def or_template(fr):
    """OR lines (multiple of shaft speed, weight) for shaft frequency fr [Hz], by the rule above."""
    o = fault_orders()
    # lines a healthy rotor, an inner-race fault or a ball fault put in the envelope spectrum
    other = []
    other += [k * o["bpfi"] for k in (1, 2, 3)]                      # IR impact train harmonics
    other += [m for m, _ in base_templates()["IR"]]                  # IR template (incl. +-1x)
    other += [o["bsf"]] + [2 * k * o["bsf"] for k in (1, 2, 3)]      # ball: BSF and even harmonics
    other = [m * fr for m in other]
    fmax = FGRID[-1]
    picked = []
    for h in range(1, N_CAND + 1):
        f0 = h * o["bpfo"] * fr
        w = tol_hz(f0) + GUARD
        if f0 + tol_hz(f0) > fmax:                                   # (c) outside the grid
            break
        n = max(1, round(f0 / fr))
        if abs(f0 - n * fr) <= w:                                    # (a) integer shaft harmonic
            continue
        if any(abs(f0 - f1) <= w for f1 in other):                   # (b) IR / ball line
            continue
        picked.append((h * o["bpfo"], 1.0 / h))                      # 1/h harmonic amplitude prior
        if len(picked) == N_KEEP:
            break
    return picked


CLS_T = ["IR", "B", "OR"]      # template classes, logit index = position + 1
OR_OFF = -10.0                 # v1's constant for "no OR detector": below any z-score score


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, pairs +h / -h (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (identical to v1)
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
        # 5) bin selection: for every (class, harmonic) S one-hot slots within the speed tolerance
        tpl = dict(base_templates())             # IR, B exactly as v1
        tpl["OR"] = or_template(fr)              # OR by the rule (BPFO, 2xBPFO on SKF 6205)
        self.or_lines = tpl["OR"]
        or_on = len(tpl["OR"]) > 0
        slots, harm_w, cls_of = [], [], []
        for c in CLS_T:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= tol_hz(f0))[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw) if hw else np.array([]))  # weighted mean
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        nc = len(CLS_T)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) logits: Normal = constant TAU (a fault must exceed a 3-sigma envelope line to win);
        #    each fault logit = its template score, same scale for IR, B and OR.
        self.head = nn.Linear(nc, 4)
        Wh = np.zeros((4, nc)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(nc):
            Wh[c + 1, c] = 1.0
        if not or_on:                            # no unambiguous OR line at this geometry/speed
            Wh[3, :] = 0.0; bh[3] = OR_OFF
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
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)   # |spectrum|
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
