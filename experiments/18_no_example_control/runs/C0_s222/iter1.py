"""Iteration 1: HandNet v1 plus a more sensitive, still physics-based ball (B) detector.

Pipeline up to the z-scored envelope spectrum is identical to v1 (t2w_base.HandNet).
IR and OR scores are computed exactly as in v1. Only the B score changes:

  score_B = max( v1 B score,                                   # v1 path, unchanged
                 mean of any two ball-family lines,            # new: 2 of 3 harmonics
                 mean of 2xBSF and one FTF sideband,           # new: cage modulation
                 single ball line / 2 )                        # new: one very strong line

Why: v1 averaged BSF (w=.5), 2xBSF and 4xBSF with fixed weights, so a ball fault that shows
only one or two of those lines (the usual case: a ball defect enters and leaves the load
zone as the cage turns, so its impacts are intermittent and the spectrum is incomplete) was
diluted below TAU. A ball defect strikes inner and outer race once each per ball spin
revolution, so 2xBSF is its main line; the spinning ball is carried by the cage, so the
impact train is amplitude modulated at FTF -> sidebands at 2xBSF +- FTF.
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (HandNet, fault_orders, FGRID, NPH, TAU)

# Rolling elements are not kinematically locked like the races: their spin skids, typically
# 1-2 % (bearing kinematics literature). v1 uses 1 % + 1 Hz for all lines; for ball lines we
# allow 1.5 % + 1 Hz. It is kept below 2 % so the 2xBSF window (4.713 x shaft) does not reach
# the IR modulation line 2xBPFI - 6x shaft (4.830 x, 2.5 % away).
TOL_BALL_REL = 0.015
# Sidebands are a sum of two frequencies with their own errors; keep v1's tighter window so
# 2xBSF - FTF (4.315 x) stays clear of the IR sideband BPFI - 1x (4.415 x, 2.3 % away).
TOL_SIDE_REL = 0.01
TOL_ABS_HZ = 1.0          # half a grid step of the 1 Hz envelope grid + window leakage, as v1


def ball_lines():
    """(multiple of shaft speed, relative tolerance) for the ball-fault family.
    3xBSF is deliberately excluded: 7.07 x shaft is 1.4 % from 2xBPFO (7.17 x), an OR line."""
    o = fault_orders()
    bsf, ftf = o["bsf"], o["ftf"]
    return [
        (bsf, TOL_BALL_REL),            # 0: BSF (defect hits one race per spin, weaker)
        (2 * bsf, TOL_BALL_REL),        # 1: 2xBSF (hits both races per spin, main line)
        (4 * bsf, TOL_BALL_REL),        # 2: 4xBSF (second harmonic of the main line)
        (2 * bsf - ftf, TOL_SIDE_REL),  # 3: lower cage sideband of 2xBSF
        (2 * bsf + ftf, TOL_SIDE_REL),  # 4: upper cage sideband of 2xBSF
    ]


# Combinations of ball lines (rows) -> evidence values. Each row is a weighted mean, so its
# value is still a z-score and is compared directly to TAU (same alarm criterion as v1).
#  - two harmonics of the family each about TAU: two independent narrow slots both reaching
#    TAU by chance is far rarer than one (healthy windows: < 1 in every B slot);
#  - 2xBSF plus a cage sideband: the modulation pattern specific to a ball defect;
#  - a single line counts with weight 1/2, i.e. it must reach 2*TAU = 6 on its own. In healthy
#    windows the largest z of the whole spectrum (at shaft harmonics, outside the ball slots)
#    stays < 5, so a line at 2*TAU inside a ball slot is not explainable by noise or by
#    shaft-speed harmonics.
COMBOS = [
    {0: 0.5, 1: 0.5},
    {0: 0.5, 2: 0.5},
    {1: 0.5, 2: 0.5},
    {1: 0.5, 3: 0.5},
    {1: 0.5, 4: 0.5},
    {1: 0.5},
    {0: 0.5},
]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)          # v1 front end and IR/OR/B scores, weights unchanged
        fr = rpm / 60.0
        F = len(FGRID)
        lines = ball_lines()
        slots = []
        for mult, rel in lines:
            f0 = mult * fr
            idx = np.where(np.abs(FGRID - f0) <= rel * f0 + TOL_ABS_HZ)[0]
            slots.append(idx)
        S = max(len(s) for s in slots)
        self.S, self.nl = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating, as v1
        self.bgather = nn.Linear(F, len(slots) * S, bias=False)
        C = np.zeros((len(COMBOS), len(slots)))
        for r, cmb in enumerate(COMBOS):
            for k, w in cmb.items():
                C[r, k] = w
        self.bcombo = nn.Linear(len(slots), len(COMBOS), bias=False)
        # Head: Normal = constant TAU (as v1); fault logits = class scores.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.bgather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.bcombo.weight.copy_(torch.tensor(C, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        Bn, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(Bn * K, 1, -1), NPH, NPH).view(Bn, K, b.F)
        zs = b.norm(m)                                   # z-score per band (v1)
        # v1 scores
        g = b.slotmax(b.gather(zs).view(Bn * K, 1, -1)).view(Bn, K, b.nh)
        sc = b.harm(g)                                   # (B, K, 3)  IR, B, OR
        # new ball evidence
        gb = self.bgather(zs).view(Bn * K, 1, -1)
        gb = nn.functional.max_pool1d(gb, self.S, self.S).view(Bn, K, self.nl)
        eb = self.bcombo(gb).max(dim=2).values           # (B, K) best ball pattern per band
        sb = torch.maximum(sc[:, :, 1], eb)
        sc = torch.stack([sc[:, :, 0], sb, sc[:, :, 2]], dim=2)
        sc = sc.max(dim=1).values                        # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
