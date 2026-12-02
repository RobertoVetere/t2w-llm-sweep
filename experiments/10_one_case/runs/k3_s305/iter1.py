"""iter1: v1 (HandNet) + a "ball fault by exclusion" path driven by band kurtosis.

Physics:
  * A spalled ball hits both races once per ball spin, but the ball spins, slips
    (2-5 % below the kinematic BSF) and moves in and out of the load zone at cage
    speed (FTF). Its impacts are therefore strongly impulsive but only weakly
    periodic at the nominal BSF, so the envelope-spectrum template of v1 (1 %
    tolerance around 2xBSF, 4xBSF, BSF) rarely reaches z = TAU.
  * Impulsiveness itself is measured without any frequency: the excess kurtosis
    E[y^4]/E[y^2]^2 - 3 of each band-passed signal is 0 for Gaussian (healthy)
    vibration and grows large when the band is dominated by short impacts.
  * Race defects (IR, OR) are impulsive too, but their impacts are strictly
    periodic at BPFI / BPFO, which v1 already detects. So: impulsive + no race
    periodicity  =>  ball. A race score >= TAU vetoes the ball-by-exclusion path,
    which keeps v1's IR / OR decisions exactly as they were.
"""
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, TAU, BANDS

# --- Impulsiveness thresholds (excess kurtosis, dimensionless, machine independent)
# Gaussian vibration has excess kurtosis 0. Estimation noise of the 4th moment for
# a band of bandwidth W observed for T=0.5 s is ~sqrt(24 / (2 W T)); for the
# narrowest band (W = 2 kHz) that is ~0.11, so K_LO = 1 is ~9 sigma above healthy.
# K_LO = 1 (raw kurtosis 4) is also the classic "beyond Gaussian, damage starting"
# alarm level; K_HI = 3 (raw kurtosis 6) is the classic "clearly impulsive" level.
K_LO = 1.0
K_HI = 3.0
# An impact is broadband: it rings every structural resonance it reaches. We
# therefore require impulsiveness in at least TWO bands (the 2nd-largest band
# kurtosis is used), so a single-band artefact (ADC glitch, electrical spike in an
# almost empty high band) cannot trigger a ball alarm.
N_BANDS_REQUIRED = 2
# Ball-by-exclusion logit = TAU + DELTA * (2 g - 1), g in [0, 1]:
#   g = 0 (Gaussian)        -> TAU - DELTA  (strictly below Normal, no false alarm)
#   g = 1 (clearly impulsive) -> TAU + DELTA (B beats Normal)
# Crossover with Normal at g = 0.5, i.e. excess kurtosis (K_LO + K_HI) / 2 = 2.
# DELTA = 1 is one z-unit, the same scale v1's harmonic scores live on.
DELTA = 1.0
EPS = 1e-12   # numerical guard for an all-zero input


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        # v1 unchanged: all fault frequencies come from fault_orders() via templates().
        self.base = HandNet(rpm)
        self.orders = fault_orders()       # kept for inspection / geometry changes
        self.K = len(BANDS)
        for p in self.parameters():
            p.requires_grad_(False)

    def band_kurtosis(self, x):
        y = self.base.fb(x)[:, 0::2, :]            # +h_k channels = band-passed signal
        m2 = (y * y).mean(dim=-1)
        m4 = (y * y * y * y).mean(dim=-1)
        return m4 / (m2 * m2 + EPS) - 3.0          # (B, K) excess kurtosis

    def forward(self, x, return_scores=False):
        _, sc = self.base(x, return_scores=True)   # (B, 3): IR, B, OR harmonic scores
        s_ir, s_b, s_or = sc[:, 0], sc[:, 1], sc[:, 2]

        kb = self.band_kurtosis(x)
        k2 = kb.sort(dim=1, descending=True).values[:, N_BANDS_REQUIRED - 1]
        g = ((k2 - K_LO) / (K_HI - K_LO)).clamp(0.0, 1.0)

        # Exclusion: periodic race evidence u >= TAU explains the impacts.
        # min(., 2 TAU - u) keeps the ball path strictly below the race logit
        # whenever v1 already declares a race fault (u > TAU  =>  2 TAU - u < u).
        u = torch.maximum(s_ir, s_or)
        b_excl = torch.minimum(TAU + DELTA * (2.0 * g - 1.0), 2.0 * TAU - u)
        b = torch.maximum(s_b, b_excl)             # v1's periodic ball evidence still counts

        normal = torch.full_like(b, TAU)
        out = torch.stack([normal, s_ir, b, s_or], dim=1)
        if return_scores:
            return out, dict(sc=sc, kurt=kb, g=g, b_excl=b_excl)
        return out
