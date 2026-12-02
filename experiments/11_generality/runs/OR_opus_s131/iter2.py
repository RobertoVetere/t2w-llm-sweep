"""iter2: v1 (t2w_base.HandNet) + an outer-race (OR) detector written from bearing physics.

iter2 change vs iter1: the OR harmonics are selected by a geometry/speed collision rule
(or_template) so that no OR line shares bins with a line an IR, ball or shaft condition produces.

Same pipeline as v1 (band-pass bank -> |.| -> envelope -> Fourier modulus -> per-band z-score
-> bin gather around fault frequencies -> harmonic weighting -> max over bands), with a third
template, OR, added. The IR and B templates, the Normal constant TAU and their head weights are
identical to v1, so IR/B/Normal decisions only change when the OR score is the largest one.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, templates, bandpass, FS, WIN, TAPS, POOL, FENV,
                      BANDS, FGRID, NPH, TAU)


N_OR_HARM = 3          # candidate OR comb lines k*BPFO, k=1..3 (same highest order as v1's 3xBPFI)
SHAFT_HARM = 3         # shaft lines 1x..3x (unbalance / misalignment / looseness) are always present


def slot_tol(f0):
    """Search half-width (Hz) around a line, identical to v1: 1 % speed/slip uncertainty + 1 Hz grid."""
    return 0.01 * f0 + 1.0


def interfering_lines():
    """Lines (multiples of shaft speed) that NON-outer-race conditions put in the envelope spectrum.

    All from fault_orders(), so they follow the geometry:
      * inner race: k*BPFI (k=1..3) and BPFI +- 1x, +- 2x shaft sidebands (defect rotates through
        the load zone, amplitude-modulated at shaft rate);
      * ball: k*BSF (k=1..4) - a spinning ball hits both races, so even and odd multiples appear;
      * shaft: 1x..SHAFT_HARM x.
    """
    o = fault_orders()
    L = [k * o["bpfi"] for k in (1, 2, 3)]
    L += [o["bpfi"] + s for s in (-2, -1, 1, 2)]
    L += [k * o["bsf"] for k in (1, 2, 3, 4)]
    L += [float(k) for k in range(1, SHAFT_HARM + 1)]
    return L


def or_template(fr):
    """OR comb (multiple of shaft speed, weight), chosen by a geometry rule, not by hand.

    Physics: an outer-race defect is fixed in the load zone, so each ball pass gives an impact of
    nearly the same strength -> clean comb at k*BPFO. Slip (1-2 %) jitters the impact period, which
    smears harmonic k k-times more than the fundamental, so its peak height falls roughly as 1/k:
    weight w_k = 1/k.
    Specificity rule: a harmonic k*BPFO is used only if its search window does not overlap the
    search window of any line another condition produces (interfering_lines()), evaluated in Hz at
    this shaft speed (overlap <=> |f_a - f_b| <= tol_a + tol_b). Otherwise an IR/B/shaft line would
    raise the OR score (iter1 kept 2xBPFO at half weight although it overlaps 3xBSF, so a ball
    fault leaked 1/3 of its 3xBSF z-score into OR). The fundamental is always kept: without it there
    is no OR detector at all.
    For the 6205 at 1730-1797 rpm: 2xBPFO overlaps 3xBSF, 3xBPFO overlaps 2xBPFI -> only BPFO is kept.
    For another geometry the rule may keep higher harmonics automatically.
    """
    o = fault_orders()
    others = [m * fr for m in interfering_lines()]
    tpl = []
    for k in range(1, N_OR_HARM + 1):
        f0 = k * o["bpfo"] * fr
        clash = any(abs(f0 - g) <= slot_tol(f0) + slot_tol(g) for g in others)
        if k == 1 or not clash:
            tpl.append((k * o["bpfo"], 1.0 / k))
    return tpl


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: +h_k / -h_k pairs (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation to the envelope rate FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections at NPH phases, DC removed (identical to v1)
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
        # 5) bin gather: v1 IR and B templates unchanged + new OR template
        tpl = dict(templates())
        tpl["OR"] = or_template(fr)
        classes = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in classes:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                # same tolerance as v1: 1 % slip/speed uncertainty + 1 Hz grid/leakage
                tol = slot_tol(f0)
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of harmonic z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        nc = len(classes)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) head: Normal = constant TAU (z=3, a priori false-alarm threshold, same as v1);
        #    each fault logit = its template score with unit weight, so OR competes with IR/B
        #    and Normal on exactly the same scale (no OR-specific threshold needed).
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
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
