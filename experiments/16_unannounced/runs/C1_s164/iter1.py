"""iter1: physics-written bearing classifier (Text-to-Weights), successor of v1 (t2w_base.HandNet).

Same signal chain as v1 (band-pass bank -> rectification -> envelope -> envelope spectrum ->
per-band z-score -> line gathering -> harmonic weighting -> max over bands -> logits).
Changes with respect to v1 (see REASONING_iter1.md):
  1. v1 only had a ball (B) template; the IR and OR logits were constant 0, so an inner-race
     fault could never be reported. iter1 adds an IR template (BPFI, 2xBPFI and the +-1x shaft
     sidebands produced by the rotating inner race passing through the load zone) and an OR
     template (BPFO and its harmonics; the outer race is stationary, so no shaft sidebands).
  2. Lines of different classes whose search windows overlap (e.g. 2xBPFI and 3xBPFO for the
     6205 geometry, 2.2 Hz apart at 1730 rpm) are ambiguous evidence and are removed from every
     template that contains them. This is computed from fault_orders(), not hard-coded.
  3. IR and OR scores are normalised by the weight of their fundamental (not by the sum of all
     weights): one fault line at z = TAU is already the per-line detection criterion of v1, and
     harmonics/sidebands can only add evidence. The B template and its normalisation are kept
     exactly as in v1 to preserve its behaviour on ball faults.
All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      CLASSES)


def line_tol(f0):
    # Search half-width around a predicted line (same rule as v1): 1 % of the frequency covers
    # the slip/contact-angle uncertainty of the kinematic formulas, +1 Hz covers the 1 Hz grid.
    return 0.01 * f0 + 1.0


def templates():
    """Per fault class: list of (order of shaft speed, weight, is_fundamental).

    Weights are physical priors on how much evidence each line carries:
      - fundamental of the defect frequency: 1.0 (always present when impacts are periodic);
      - 2nd harmonic: 0.5 (impulse trains have harmonics, decaying with the low-pass of the
        envelope detector and with impact jitter);
      - 3rd harmonic: 0.25 (same argument, one more step);
      - +-1x shaft sidebands of BPFI: 0.25 each (amplitude modulation of the inner-race defect
        as it rotates in and out of the load zone; weaker than the carrier).
    B is v1's template unchanged (2xBSF and 4xBSF are the ball-spin lines seen when the ball
    defect hits both races; BSF itself 0.5); normalisation by the sum, as in v1.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0, True), (2 * o["bpfi"], 0.5, False),
               (o["bpfi"] - 1.0, 0.25, False), (o["bpfi"] + 1.0, 0.25, False)],
        "B":  [(2 * o["bsf"], 1.0, True), (4 * o["bsf"], 1.0, False), (o["bsf"], 0.5, False)],
        "OR": [(o["bpfo"], 1.0, True), (2 * o["bpfo"], 0.5, False), (3 * o["bpfo"], 0.25, False)],
    }


# How each class score is normalised: "fund" = divide by the fundamental's weight (one line at
# z = TAU is sufficient, extra lines add evidence); "sum" = weighted mean (v1's rule, kept for B).
NORM = {"IR": "fund", "B": "sum", "OR": "fund"}
FAULTS = ["IR", "B", "OR"]


def resolved_templates(fr):
    """Remove non-fundamental lines that overlap a line of another class (ambiguous evidence)."""
    tpl = templates()
    out = {}
    for c in FAULTS:
        keep = []
        for mult, wt, fund in tpl[c]:
            f0 = mult * fr
            clash = any(abs(f0 - m2 * fr) <= line_tol(f0) + line_tol(m2 * fr)
                        for c2 in FAULTS if c2 != c for m2, _, _ in tpl[c2])
            if fund or not clash:
                keep.append((mult, wt, fund))
        out[c] = keep
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank, pairs +h/-h (unchanged from v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) sum of pairs -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation to the envelope rate
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections in NPH phases with a Hann window, DC removed (unchanged)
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
        # 5) line gathering: one slot group per (class, line), max inside the search window
        tpl = resolved_templates(fr)
        slots, owner, wts = [], [], []
        for ci, c in enumerate(FAULTS):
            fund_w = sum(wt for _, wt, fund in tpl[c] if fund)
            tot_w = sum(wt for _, wt, _ in tpl[c])
            den = fund_w if NORM[c] == "fund" else tot_w
            for mult, wt, _ in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= line_tol(f0))[0]
                if len(idx) == 0:          # line outside the envelope grid: no evidence slot
                    continue
                slots.append(idx)
                owner.append(ci)
                wts.append(wt / den)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition (max-neutral)
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        for s, (ci, wt) in enumerate(zip(owner, wts)):
            H[ci, s] = wt
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (v1's a-priori z threshold); fault logit = its score,
        # so a fault wins only when its evidence exceeds TAU and exceeds the other faults.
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
        sc = self.harm(g).max(dim=1).values             # (B, 3), best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
