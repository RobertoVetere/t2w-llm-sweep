"""iter2: iter1 + the load-zone modulation line (1x shaft in the envelope) as secondary IR evidence.

iter1 = v1 (t2w_base.HandNet) + an inner-race (IR) detector written from bearing physics.

iter2 change (IR row only):
  * The envelope of an IR fault is e(t) = a(t) * sum_k p(t - k/BPFI), where a(t) is the load-zone
    gain seen by the rotating defect, periodic at fr.  Its spectrum is A(f) convolved with the
    BPFI comb: lines at n*BPFI +- m*fr for n = 0, 1, 2, ...  The n = 0 member of that family is
    the modulation itself: m*fr around DC, i.e. the 1x shaft line *in the envelope spectrum of a
    high-frequency resonance band*.  Carrier (n=1, m=0), sidebands (n=1, m=+-1) and this line
    (n=0, m=1) are three members of the same physical family.
  * It is NOT the 1x of unbalance: unbalance is a low-frequency sinusoid outside the demodulated
    bands (>= 1 kHz) and does not modulate their envelope.  Neither does an OR defect
    (stationary, inside the load zone: constant gain) nor a ball defect (modulated at the cage
    rate FTF, not at fr).  So the envelope 1x line separates IR from B/OR physically.
  * Because other mechanisms (looseness, rubbing) can also modulate the resonance at fr, it gets
    the secondary weight 0.5 (v1's convention for a weaker / less specific line), so it can only
    *support* BPFI evidence: alone it would need z >= TAU * 2.5 / 0.5 = 15 to fire.
  * 2x, 3x ... (m >= 2) are not used: they depend on load-zone shape and 2x is also the classic
    misalignment line; m = 1 is the fundamental of any fr-periodic gain.

Unchanged from v1: filter bank, rectification, envelope, envelope spectrum, per-band z-score,
B and OR templates, Normal logit = TAU, max over bands.  Only the IR row is new.

IR physics (envelope analysis):
  * A spall on the inner race is struck by the balls at BPFI = fault_orders()['bpfi'] * fr.
  * The defect rotates with the shaft, so it passes through the radial load zone once per
    revolution: the impact train is amplitude-modulated at the shaft rate fr.  In the envelope
    spectrum this puts energy at the carrier BPFI and at sidebands BPFI -/+ n*fr.
  * Which side (lower / upper) dominates depends on the load-zone shape and phase, so each
    sideband order n is read as max(BPFI - n fr, BPFI + n fr): physically symmetric template.
  * n = 0, 1, 2 are used.  n = 3 is NOT used: for common geometries (bpfi - 3 ~ bsf, since
    bpfi - bsf ~ 3 for 6205-type bearings) it falls on BSF and would make IR and Ball templates
    share evidence; the template is kept disjoint from B and OR (same rule as v1: "harmonics
    chosen not to overlap").  The code checks the overlap from fault_orders() at construction
    time, so a different geometry automatically keeps or drops each sideband.
  * Weights 1 (carrier), 1 (first sideband pair), 0.5 (second pair): modulation sidebands decay
    with order; the 1 / 1 / 0.5 profile mirrors v1's convention for a weaker secondary line.
  * The IR score is the weighted mean of z-scores, compared to the same a-priori TAU = 3 used
    for B and OR (Normal logit), so no new threshold is introduced.  A weighted mean needs the
    carrier AND its sidebands to be raised together: an isolated spurious line cannot fire it.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU, CLASSES,
                      fault_orders, templates, bandpass)

REL_TOL = 0.01   # +-1 % speed/geometry uncertainty (same as v1)
ABS_TOL = 1.0    # +-1 Hz = one bin of FGRID (same as v1)
W_MOD = 0.5      # weight of the envelope-1x (load-zone modulation) line: secondary, as v1's 0.5


def tol_hz(f):
    return REL_TOL * f + ABS_TOL


def ir_template():
    """[(list of shaft-orders read with a max, weight)] for the inner race."""
    o = fault_orders()
    b = o["bpfi"]
    # orders used by the other classes (B, OR) and the shaft harmonics 1x..4x (always present
    # through unbalance/misalignment, not specific to IR) -> IR lines must avoid them
    other = [m for c in ("B", "OR") for m, _ in templates()[c]]
    other += [o["bsf"], 3 * o["bsf"], o["ftf"], 1.0, 2.0, 3.0, 4.0]
    tpl = []
    for n, wt in [(0, 1.0), (1, 1.0), (2, 0.5)]:
        cands = sorted({b - n, b + n})
        keep = []
        for m in cands:
            # overlap test in orders: two windows of +-(1 % + 1 Hz) overlap if the orders are
            # closer than 2 % of their size plus 2 Hz; evaluated at a low reference speed
            # (fr = 10 Hz, 600 rpm) where the 1 Hz term is widest in orders -> conservative.
            fr_ref = 10.0
            ok = all(abs(m - q) * fr_ref > tol_hz(m * fr_ref) + tol_hz(q * fr_ref) for q in other)
            if ok and m > 0:
                keep.append(m)
        if keep:
            tpl.append((keep, wt))
    # iter2: n = 0, m = 1 member of the BPFI family = envelope 1x shaft (load-zone modulation).
    # Checked only against the B / OR template lines and the ball / cage lines (it is a shaft
    # harmonic itself, so the shaft-harmonic exclusion above does not apply to it).
    bo = [m for c in ("B", "OR") for m, _ in templates()[c]] + [o["bsf"], 3 * o["bsf"], o["ftf"]]
    fr_ref = 10.0
    if all(abs(1.0 - q) * fr_ref > tol_hz(fr_ref) + tol_hz(q * fr_ref) for q in bo):
        tpl.append(([1.0], W_MOD))
    return tpl


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank (+h / -h pairs), identical to v1
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) |y| = relu(h) + relu(-h)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimate -> envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases (modulus via relu + max)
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
        # 5) bin selection.  Each slot = union of +-tol windows around its orders; slot max
        #    = max over those bins (for IR sidebands: max over lower/upper sideband).
        tpl = templates()
        groups = [("IR", ir_template()),
                  ("B", [([m], wt) for m, wt in tpl["B"]]),
                  ("OR", [([m], wt) for m, wt in tpl["OR"]])]
        slots, harm_w = [], []
        for _, items in groups:
            hw = []
            for mults, wt in items:
                idx = np.unique(np.concatenate(
                    [np.where(np.abs(FGRID - m * fr) <= tol_hz(m * fr))[0] for m in mults]))
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))    # weighted mean of z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))          # rows: IR, B, OR scores
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = TAU (a-priori z threshold); fault c = its score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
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
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
