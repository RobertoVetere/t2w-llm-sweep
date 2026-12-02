"""iter1: v1 (t2w_base.HandNet) + an outer-race (OR) detector written from bearing physics.

Unchanged from v1: filter bank, rectification, envelope at 1500 Hz, Fourier projections,
per-band z-score, IR and B templates, Normal logit = TAU.  The Normal/IR/B logits are
therefore bit-identical to v1 for every input.

New: OR logit = harmonic-sum evidence at BPFO (from t2w_base.fault_orders()).

Physics of the OR template
--------------------------
* An outer-race defect is fixed in space (the outer ring does not rotate). Every ball that
  passes over it produces an impact, at the ball-pass frequency of the outer race BPFO.
  Because the defect does not move through the load zone, the impact amplitude is NOT
  modulated by shaft rotation: the envelope spectrum is a plain harmonic series k*BPFO,
  without the +-1x shaft sidebands that characterise IR faults.
* Rolling elements slip by 1-2 %, so the impact period jitters. A jitter of dT smears
  harmonic k over k times more frequency, so the fundamental is the most reliable line and
  higher harmonics are progressively weaker and broader. A detector that requires all
  harmonics (a plain weighted mean, as for IR/B) is diluted when only the fundamental
  survives, which is what happened with the failure case. We therefore use a progressive
  harmonic sum: evidence = max( z(BPFO), mean(z(BPFO), z(2*BPFO)) ). The second term only
  exceeds the first when the 2nd harmonic is stronger than the fundamental (sharp impacts),
  and it still needs the fundamental to contribute.
* Harmonics: candidates 1x..4x BPFO, but any harmonic whose tolerance window overlaps an
  IR or B line is dropped automatically by _collides() (it would let IR/B faults feed the
  OR score). For the 6205 geometry: 2x BPFO (7.17 orders) overlaps 3x BSF (7.07),
  3x BPFO (10.75) overlaps 2x BPFI (10.83), 4x BPFO (14.34) overlaps 6x BSF (14.14), so
  only the fundamental survives and the OR evidence is z(BPFO). On a bearing geometry where
  2x BPFO is clean, the progressive sum max(z1, (z1+z2)/2) is used automatically.
* Same decision threshold as every other class: the OR logit is the raw z evidence and
  wins over Normal only if it exceeds TAU (a z-score of 3, fixed a priori in v1).
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import HandNet, fault_orders, FGRID, NPH, TAU

OR_HARMONICS = (1, 2, 3, 4)   # candidates; colliding ones are removed by _collides()


def _tol(f0):
    # same tolerance as v1: 1 % slip of the fault frequency + 1 Hz grid spacing
    return 0.01 * f0 + 1.0


def _collides(h, o, fr):
    """True if harmonic h of BPFO lies within the joint tolerance of an IR or B line
    (BPFI harmonics 1..3, BPFI +- 1x shaft sidebands, BSF harmonics 1..6).
    Physical reason: such a slot would respond to IR/B faults and steal them as OR."""
    f = h * o["bpfo"] * fr
    others = [k * o["bpfi"] for k in (1, 2, 3)] + [o["bpfi"] - 1, o["bpfi"] + 1] \
        + [k * o["bsf"] for k in range(1, 7)]
    return any(abs(m * fr - f) < _tol(f) + _tol(m * fr) for m in others)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)                  # v1, untouched
        b = self.base
        fr = rpm / 60.0
        o = fault_orders()
        F = b.F
        # 1) OR bin selection: one slot per kept BPFO harmonic (fundamental always kept;
        #    it is the line the defect cannot avoid producing)
        harms = [h for h in OR_HARMONICS if h == 1 or not _collides(h, o, fr)]
        harms = harms[:2]                         # progressive sum over the first two
        self.n_or = len(harms)
        slots = []
        for h in harms:
            f0 = h * o["bpfo"] * fr
            slots.append(np.where(np.abs(FGRID - f0) <= _tol(f0))[0])
        S = max(len(s) for s in slots)
        self.S_or = S
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition (max unaffected)
        self.or_gather = nn.Linear(F, len(slots) * S, bias=False)
        self.or_slotmax = nn.MaxPool1d(S, S)
        # 2) progressive harmonic sum: row n = mean of the first n+1 harmonics
        C = np.zeros((self.n_or, self.n_or))
        for n in range(self.n_or):
            C[n, : n + 1] = 1.0 / (n + 1)
        self.or_comb = nn.Linear(self.n_or, self.n_or, bias=False)
        with torch.no_grad():
            self.or_gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.or_comb.weight.copy_(torch.tensor(C, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                         # x: (B, 1, 24000)
        b = self.base
        # shared front-end (identical to HandNet.forward)
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, b.F)
        zs = b.norm(m)                            # (B, K, F) z-scored envelope spectra
        # v1 IR/B scores and logits
        g = b.slotmax(b.gather(zs).view(B * K, 1, -1)).view(B, K, b.nh)
        sc = b.harm(g).max(dim=1).values
        out = b.head(sc)                          # N = TAU, IR, B, OR = -10 (placeholder)
        # OR evidence: best bin per harmonic, progressive sum, best combination, best band
        go = self.or_slotmax(self.or_gather(zs).view(B * K, 1, -1)).view(B, K, self.n_or)
        ev = self.or_comb(go).max(dim=2).values.max(dim=1).values      # (B,)
        # OR logit = evidence (compared against Normal = TAU like IR and B)
        out = torch.cat([out[:, :3], ev[:, None]], dim=1)
        return out
