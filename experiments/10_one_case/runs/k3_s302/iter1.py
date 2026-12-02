"""iter1: v1 (envelope-spectrum template matching) + an impulsiveness detector for ball faults.

Physics of the change
---------------------
A spalled ball does not hit the races with a clean period: the ball spins about an axis that
wanders, the defect only touches a race when it faces it, and the ball is carried in and out of
the load zone at cage speed (FTF).  The result is a train of *impacts* (structural resonance
ringing, i.e. impulsive vibration) whose envelope spectrum is smeared, so v1's lines at 2xBSF /
4xBSF / BSF rarely stand out.  What the defect cannot hide is the impulsiveness itself.

Impulsiveness is measured scale-free with the excess kurtosis of each band-passed signal:
  kappa_k = E[y_k^4] / E[y_k^2]^2 - 3
* Any stationary Gaussian vibration (healthy bearing: many small random contacts, broadband
  noise) has kappa = 0 in every band, whatever the bandwidth, gain or machine.
* A signal made of bursts that are present a fraction d of the time has kurtosis 3/d, i.e.
  kappa = 3 (1/d - 1).  Impacts every ~1/(2 BSF) ringing for about half of that period
  (d = 0.5) already give kappa = 3; shorter rings give more.  KAPPA0 = 3 (d = 0.5) is therefore
  the level at which we call a band fully "impulsive".

Decision logic (race lines keep priority, so IR/OR behaviour of v1 is preserved):
* IR and OR logits are v1's, unchanged.
* B logit = max(v1 ball-line score, ZC * min(1, kappa_max / KAPPA0)).
  ZC = sqrt(2 ln F) is the expected maximum of F independent unit-z values, i.e. the height the
  tallest bin of a featureless z-scored envelope spectrum reaches by chance.  A race template
  score below ZC is not evidence of periodicity (it is what the most prominent random bin
  reaches), so an impulsive signal with only chance-level race lines is attributed to the
  rolling element; a genuine IR/OR fault (z well above ZC at BPFI/BPFO) still wins.
* Normal logit = TAU (v1).  B only exceeds TAU when kappa_max > KAPPA0 * TAU / ZC (~2.5,
  bursts occupying < ~55 % of the time), far from Gaussian (0).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, FGRID, TAU, BANDS, WIN, TAPS  # noqa: F401

# Number of envelope-spectrum bins examined per band (FGRID); chance-level max z of a
# featureless spectrum ~ sqrt(2 ln F)  (extreme value of F Gaussian samples).
ZC = math.sqrt(2.0 * math.log(len(FGRID)))
# Excess kurtosis of a burst signal with duty cycle d: 3(1/d - 1); d = 0.5 -> 3.
DUTY_IMPULSIVE = 0.5
KAPPA0 = 3.0 * (1.0 / DUTY_IMPULSIVE - 1.0)
EPS = 1e-12   # numerical guard only (signal powers are many orders larger)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.rpm = float(rpm)
        # Fault orders come from the bearing geometry (t2w_base.fault_orders); HandNet builds its
        # BPFI / BSF / BPFO templates from the same function, so changing the geometry there
        # changes every frequency used here.
        self.orders = fault_orders()
        self.v1 = HandNet(rpm)
        K = len(BANDS)
        # Select the "+h" channel of each band pair from the v1 filter bank (no new weights:
        # a 1x1 conv that picks channel 2k for band k).
        self.pick = nn.Conv1d(2 * K, K, 1, bias=False)
        Wp = np.zeros((K, 2 * K, 1))
        for k in range(K):
            Wp[k, 2 * k, 0] = 1.0
        with torch.no_grad():
            self.pick.weight.copy_(torch.tensor(Wp, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def kurtosis(self, x):
        """Excess kurtosis of each band-passed signal: (B, K). Gaussian -> 0."""
        h = self.v1.fb(x)                      # (B, 2K, L)   +h_k / -h_k
        yk = self.pick(h)                      # (B, K, L)    band-passed signal
        yk = yk - yk.mean(dim=-1, keepdim=True)
        m2 = (yk * yk).mean(dim=-1)
        m4 = (yk * yk * yk * yk).mean(dim=-1)
        return m4 / (m2 * m2 + EPS) - 3.0

    def forward(self, x, return_parts=False):  # x: (B, 1, WIN)
        out, sc = self.v1(x, return_scores=True)          # v1 logits and class scores (IR,B,OR)
        kap = self.kurtosis(x)                            # (B, K)
        kmax = kap.max(dim=1).values                      # most impulsive band
        b_imp = ZC * torch.clamp(kmax / KAPPA0, 0.0, 1.0)  # impulsiveness evidence, capped at ZC
        logits = out.clone()
        logits[:, 2] = torch.maximum(out[:, 2], b_imp)
        if return_parts:
            return logits, dict(v1=out, kappa=kap, b_imp=b_imp)
        return logits
