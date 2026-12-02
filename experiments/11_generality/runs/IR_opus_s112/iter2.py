"""iter2: iter1 (v1 + inner-race detector) with a kinematic collision guard on the IR template.

Unchanged from iter1 / v1: filter bank (5 bands), rectification, envelope at 1500 Hz, envelope
spectrum by 8-phase Fourier projections, z-score per band (parameter-free LayerNorm), bin gathering
with tolerance 1 % + 1 Hz, B and OR templates and weights (B and OR logits are bit-identical to v1),
MaxPool over bands, Normal logit = TAU.

IR physics (from iter1):
  An inner-race spall rotates with the shaft; every rolling element hits it -> impacts at BPFI.
  The spall crosses the load zone once per revolution -> the impact train is amplitude-modulated at
  fr: envelope lines at BPFI, 2 BPFI, BPFI +/- fr and 1x. Shaft modulation is IR-specific among the
  fault classes (OR spall is stationary, ball spall is modulated at FTF), but 1x alone can be
  unbalance/looseness, so it is only counted up to the level of the BPFI carrier:
      mod = max(z(1x), z(BPFI - fr), z(BPFI + fr))
      IR  = [1.0 z(BPFI) + 0.5 z(2 BPFI) + 0.5 min(mod, z(BPFI))] / W_TOT

NEW in iter2 -- collision guard (same rule v1 states for its own templates: "harmonics chosen not
to overlap"):
  A secondary IR line (2 BPFI, BPFI - fr, BPFI + fr) is only used if its gathering window does not
  overlap the window of a line that another fault class produces strongly:
      OR : k * BPFO, k = 1..4   (stationary spall -> sharp, periodic impacts -> rich harmonic series)
      B  : k * BSF,  k = 1..4   (ball spall hits both races -> BSF and 2 BSF families)
  Two windows overlap when |f1 - f2| <= tol(f1) + tol(f2), tol(f) = 0.01 f + 1 Hz (v1 tolerance).
  For the SKF 6205 geometry 2 BPFI = 10.830 fr and 3 BPFO = 10.754 fr differ by only 0.7 %, below
  the 2 % joint tolerance, at every speed: in iter1 a pure OR fault pushed the IR score up through
  its 3rd BPFO harmonic (synthetic OR train: IR score 1.78). The colliding line is ambiguous
  evidence, so it is dropped and the remaining weights are renormalised (W_TOT is the sum of the
  weights actually used), which keeps the score on the z scale and keeps the a-priori TAU = 3.
  The BPFI fundamental and the 1x line are never dropped: BPFI is the defining IR frequency and 1x
  is not a fault frequency of B or OR (it only enters capped by z(BPFI)).
  Everything is recomputed from fault_orders() and rpm, so on another geometry the guard keeps
  2 BPFI if it no longer collides.
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, templates, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU, CLASSES)

# Weights of the IR evidence (physical argument, as in iter1):
#  - BPFI fundamental 1.0: defining line of the fault.
#  - 2 BPFI 0.5: IR impacts reach the sensor through a rotating, time-varying path (inner ring ->
#    rolling element -> outer ring), the load-zone modulation spreads energy into sidebands, so
#    harmonics are weaker than for OR (where v1 weights 1x and 2x BPFO equally).
#  - shaft modulation 0.5: supporting evidence only, gated by the carrier.
W_BPFI, W_2BPFI, W_MOD = 1.0, 0.5, 0.5
N_CONFLICT_HARM = 4      # harmonics of BPFO / BSF checked for collisions: the envelope spectrum
                         # of a localized race/ball fault shows a clear series of a few harmonics;
                         # beyond the 4th they fall at > 400 Hz where the per-band z is weak.


def tol_hz(f):
    """Gathering half-width of v1: 1 % (speed and geometry uncertainty) + 1 Hz (one bin)."""
    return 0.01 * f + 1.0


def conflict_lines(fr):
    """Envelope lines (Hz) that OR and B faults produce strongly (all from fault_orders())."""
    o = fault_orders()
    return [k * o["bpfo"] * fr for k in range(1, N_CONFLICT_HARM + 1)] + \
           [k * o["bsf"] * fr for k in range(1, N_CONFLICT_HARM + 1)]


def collides(f, fr):
    return any(abs(f - g) <= tol_hz(f) + tol_hz(g) for g in conflict_lines(fr))


def ir_template(fr):
    """IR slots as (name, multiple of shaft speed). Secondary lines that collide with OR/B lines
    are removed (see docstring). Order: bpfi, [2bpfi], then the modulation group (1x first)."""
    o = fault_orders()
    bpfi = o["bpfi"]
    out = [("bpfi", bpfi)]
    if not collides(2 * bpfi * fr, fr):
        out.append(("2bpfi", 2 * bpfi))
    out.append(("1x", 1.0))                     # shaft order (kinematic, not a fault frequency)
    for name, m in (("bpfi-1x", bpfi - 1.0), ("bpfi+1x", bpfi + 1.0)):
        if not collides(m * fr, fr):
            out.append((name, m))
    return out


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
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y|
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections (Hann, DC removed), 8 phases -> modulus by max (identical to v1)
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

        # 5) bin gathering. Slot list: B (3), OR (2) exactly as v1, then the IR slots.
        tpl = templates()
        slots = []
        slot_of = {}
        for c in ["B", "OR"]:
            for q, (mult, wt) in enumerate(tpl[c]):
                slot_of[(c, q)] = len(slots)
                slots.append(mult * fr)
        irt = ir_template(fr)
        self.ir_names = [n for n, _ in irt]
        for name, mult in irt:
            slot_of[("IR", name)] = len(slots)
            slots.append(mult * fr)
        idxs = [np.where(np.abs(FGRID - f0) <= tol_hz(f0))[0] for f0 in slots]
        S = max(len(s) for s in idxs)
        self.S, self.nh = S, len(idxs)
        G = np.zeros((len(idxs) * S, F))
        for s, idx in enumerate(idxs):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(idxs) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)

        # 6) shaft-modulation evidence: max over the contiguous modulation slots (1x [+ sidebands])
        self.mod_lo = slot_of[("IR", "1x")]
        self.n_mod = self.nh - self.mod_lo        # 1x and the surviving sidebands are the last slots
        self.modmax = nn.MaxPool1d(self.n_mod, self.n_mod)
        # gap = relu(z(BPFI) - mod)  ->  min(mod, z(BPFI)) = z(BPFI) - gap
        self.gap = nn.Linear(self.nh + 1, 1, bias=False)
        Wg = np.zeros((1, self.nh + 1))
        Wg[0, slot_of[("IR", "bpfi")]] = 1.0
        Wg[0, self.nh] = -1.0                     # last feature = mod

        # 7) class scores (IR, B, OR) as weighted means of z-scores; features = [slots, mod, gap]
        has2 = ("IR", "2bpfi") in slot_of
        w_tot = W_BPFI + (W_2BPFI if has2 else 0.0) + W_MOD   # weights actually used -> z scale
        self.w_tot = w_tot
        H = np.zeros((3, self.nh + 2))
        for c, row in (("B", 1), ("OR", 2)):
            hw = np.array([wt for _, wt in tpl[c]])
            hw = hw / hw.sum()                     # v1 normalisation, unchanged
            for q in range(len(hw)):
                H[row, slot_of[(c, q)]] = hw[q]
        H[0, slot_of[("IR", "bpfi")]] = (W_BPFI + W_MOD) / w_tot     # W_BPFI*b + W_MOD*(b - gap)
        if has2:
            H[0, slot_of[("IR", "2bpfi")]] = W_2BPFI / w_tot
        H[0, self.nh + 1] = -W_MOD / w_tot
        self.harm = nn.Linear(self.nh + 2, 3, bias=False)

        # 8) head: Normal = constant TAU (a-priori z threshold), fault logits = their score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        Wh[1, 0] = 1.0     # IR
        Wh[2, 1] = 1.0     # B
        Wh[3, 2] = 1.0     # OR
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.gap, Wg), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        mod = self.modmax(g[..., self.mod_lo:].reshape(B * K, 1, self.n_mod)).view(B, K, 1)
        gap = torch.relu(self.gap(torch.cat([g, mod], dim=-1)))
        sc = self.harm(torch.cat([g, mod, gap], dim=-1))  # (B, K, 3): IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
