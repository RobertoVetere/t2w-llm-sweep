"""iter2: v1 (HandNet) + impulsiveness gate (iter1) + POSITIVE line attribution.

What changes with respect to iter1
  iter1 called every impulsive window that v1 left as Normal a ball fault "by
  exclusion". That is right for these cases but wrong in principle: an impulsive
  IR or OR fault that v1 misses (race score a bit below TAU) would also be called
  B. iter2 replaces exclusion with attribution:

  * Impulsiveness (band kurtosis, iter1, unchanged) says THAT there are impacts.
  * The envelope spectrum says WHICH component makes them: for each fault family
    c in {IR, B, OR} we take its line evidence L_c = max z-score (best band) in a
    window around its fundamental impact rate(s). The impacts are attributed to the
    family whose line clearly dominates the others.
  * Ball lines get a slip-tolerant window (down to 5 % below kinematic BSF),
    races keep v1's 1 % + 1 Hz tolerance (race defect rates are locked to the
    shaft and cage; only the ball spin is free to slip).

  Attribution logit for family c:
      A_c = TAU + min( DELTA*(2g - 1),  L_c - max(L_other, LINE_FLOOR) )
  and it is capped at 2*TAU - (largest v1 score of the other two families), so
  whenever v1 already declares a fault (score > TAU) that decision is kept exactly.
  Final fault logit = max(v1 score, A_c). Normal stays the constant TAU.
"""
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, TAU, BANDS, FGRID, NPH

# ---------------- impulsiveness gate (unchanged from iter1) ----------------
# Excess kurtosis is 0 for Gaussian vibration. Estimator noise for the narrowest
# band (W = 2 kHz, T = 0.5 s) is ~sqrt(24/(2WT)) = 0.11, so K_LO = 1 (raw 4, the
# classic "damage starting" level) is ~9 sigma above healthy; K_HI = 3 (raw 6) is
# the classic "clearly impulsive" level.
K_LO, K_HI = 1.0, 3.0
# An impact rings every resonance it reaches: require impulsiveness in >= 2 bands.
N_BANDS_REQUIRED = 2
# One z-unit, the scale on which v1's scores live.
DELTA = 1.0
EPS = 1e-12

# ---------------- line windows ----------------
# Race defects: impact rate locked to shaft and cage kinematics; v1's tolerance is
# kept: 1 % of the line (cage slip) + 1 Hz (spacing of the envelope-spectrum grid).
RACE_REL_TOL = 0.01
ABS_TOL_HZ = 1.0
# Ball defect: the ball's spin is not kinematically locked; it slides and spins,
# so its impact rate typically falls 2-5 % BELOW the kinematic BSF (rolling with
# slip can only make it slower, never faster). Window: [-5 %, +1 %] (+1 Hz).
BALL_SLIP = 0.05
# A competing family whose line is weaker than TAU - DELTA = 2 z-units is just
# noise; it should not be needed to "lose" to it. So a family must exceed both
# its rivals and this floor to take the attribution. This also prevents a
# healthy-but-impulsive machine (looseness, cavitation...) with only noise lines
# from being given a fault label by a tiny accidental margin.
LINE_FLOOR = TAU - DELTA


def _mask(f0_hz, lo_rel, hi_rel):
    m = (FGRID >= f0_hz * (1 - lo_rel) - ABS_TOL_HZ) & (FGRID <= f0_hz * (1 + hi_rel) + ABS_TOL_HZ)
    return m


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)              # v1 unchanged, frequencies from fault_orders()
        o = fault_orders()
        fr = rpm / 60.0
        # Fundamental impact-rate lines of each family (multiples from fault_orders):
        #   IR : BPFI          (each roller passes the inner-race spall)
        #   B  : BSF, 2xBSF    (a ball spall strikes inner AND outer race once per spin;
        #                       2xBSF is the impact rate, BSF appears via the asymmetry)
        #   OR : BPFO
        masks = [
            _mask(o["bpfi"] * fr, RACE_REL_TOL, RACE_REL_TOL),
            _mask(o["bsf"] * fr, BALL_SLIP, RACE_REL_TOL) | _mask(2 * o["bsf"] * fr, BALL_SLIP, RACE_REL_TOL),
            _mask(o["bpfo"] * fr, RACE_REL_TOL, RACE_REL_TOL),
        ]
        M = torch.tensor(np.stack(masks), dtype=torch.bool)   # (3, F)
        self.register_buffer("mask", M)
        for p in self.parameters():
            p.requires_grad_(False)

    def band_kurtosis(self, x):
        y = self.base.fb(x)[:, 0::2, :]
        m2 = (y * y).mean(dim=-1)
        m4 = (y * y * y * y).mean(dim=-1)
        return m4 / (m2 * m2 + EPS) - 3.0

    def zspec(self, x):
        """z-scored envelope spectrum per band, exactly as inside v1: (B, K, F)."""
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, b.F)
        return b.norm(m)

    def forward(self, x, return_scores=False):
        _, sc = self.base(x, return_scores=True)            # (B, 3): IR, B, OR
        kb = self.band_kurtosis(x)
        k2 = kb.sort(dim=1, descending=True).values[:, N_BANDS_REQUIRED - 1]
        g = ((k2 - K_LO) / (K_HI - K_LO)).clamp(0.0, 1.0)

        zs = self.zspec(x)                                   # (B, K, F)
        neg = torch.finfo(zs.dtype).min
        L = torch.stack([zs.masked_fill(~self.mask[c], neg).amax(dim=(1, 2)) for c in range(3)], dim=1)

        imp = TAU + DELTA * (2.0 * g - 1.0)                  # impulsiveness vote, (B,)
        logits = []
        for c in range(3):
            others = [j for j in range(3) if j != c]
            rival_line = torch.maximum(L[:, others].amax(dim=1), torch.full_like(g, LINE_FLOOR))
            A = TAU + torch.minimum(imp - TAU, L[:, c] - rival_line)
            # keep v1's fault decisions: if v1 scores another family above TAU,
            # 2*TAU - s_other < s_other, so this path can never overturn it.
            A = torch.minimum(A, 2.0 * TAU - sc[:, others].amax(dim=1))
            logits.append(torch.maximum(sc[:, c], A))
        normal = torch.full_like(g, TAU)
        out = torch.stack([normal] + logits, dim=1)
        if return_scores:
            return out, dict(sc=sc, kurt=kb, g=g, L=L)
        return out
