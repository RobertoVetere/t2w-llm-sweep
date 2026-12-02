"""iter2: v1 (HandNet) + an impulsiveness (band kurtosis) ball path that is gated so that
v1 is reproduced exactly on every window v1 already labels IR or OR.

Physics of the change
---------------------
A race defect sits at a fixed place (outer race) or turns with the shaft (inner
race), so every rolling element strikes it at a strictly regular rate: the
envelope spectrum shows clean lines at BPFO / BPFI, which v1 already detects.
A ball defect is different: the ball spins about an axis that wanders inside the
cage pocket, so the defect does not strike the races on every spin, and the
impacts are further modulated by the cage (FTF) as the ball moves in and out of
the load zone. The result is a train of strong but irregular impacts: the
vibration is very impulsive, yet the envelope spectrum has no clean 2xBSF comb
(energy is smeared over many bins, raising z everywhere a little).

Impulsiveness is measured with the kurtosis of each band-passed signal
K = E[v^4] / E[v^2]^2 (Gaussian noise -> 3; sinusoids -> 1.5; impact trains -> >>3).
Healthy bearings produce near-Gaussian broadband vibration, so a large kurtosis
means a localized defect is being struck. If no race line explains it, the
remaining localized-defect hypothesis is the rolling element (ball).

B logit = max( v1 harmonic B score,
               I * (TAU + M) * 1[max(IR, OR score) < TAU] )
(iter1 used a soft penalty KAPPA*relu(race-TAU) instead of the hard gate; see
REASONING_iter2.md for why the gate is the physically correct form.)
where I in [0, 1] is a ramp on the largest band kurtosis.
IR / OR / Normal logits are exactly v1's.
"""
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, BANDS, TAPS, TAU, FS, WIN

# --- impulsiveness thresholds -------------------------------------------------
# Kurtosis of Gaussian noise is 3. The estimator's std is sqrt(24 / N_eff); for a
# band of width W observed for T = WIN/FS = 0.5 s, N_eff ~ 2*W*T >= 2*2000*0.5 =
# 2000 independent samples (narrowest band), i.e. std ~ 0.11. Healthy machinery
# adds deterministic components (sinusoids, K = 1.5) which only lower kurtosis.
# K0 = 2 x Gaussian (excess kurtosis = 3, ~27 std above Gaussian): a signal this
# impulsive needs about half of its 4th-moment from transients -> start of the ramp.
K0 = 2.0 * 3.0
# K1 = 3 x Gaussian: an impact train with duty cycle ~1/9 or less (one ~1 ms
# ringing burst every ~10 ms, i.e. impacts at roughly BSF-order rates) -> full belief.
K1 = 3.0 * 3.0
# M: margin (in v1's z units) by which a fully impulsive, unexplained window must
# exceed the Normal logit (constant TAU). Half a z-unit: decisive but small, so
# that it never outranks a race line that is above TAU (see RACE_GATE).
M = 0.5
# Race gate (replaces iter1's KAPPA). A BPFI/BPFO line above the detection
# threshold TAU is a *specific* periodic explanation of the impacts: an inner- or
# outer-race spall is struck at a strictly regular rate, and kurtosis alone cannot
# tell which component is struck. Therefore the aperiodic-impulse ball hypothesis
# may only relabel windows in which NO race line reaches TAU (windows v1 calls
# Normal). With iter1's soft penalty (KAPPA = 2) an impulsive race fault whose
# line sat in (TAU, TAU + M/(KAPPA+1)) = (3, 3.17) flipped from v1's correct IR/OR
# to B. The gate threshold is v1's own a-priori TAU, so v1's decision is
# reproduced exactly for every window where v1 reports any race fault.
RACE_GATE = TAU
EPS = 1e-12   # numerical guard for the division only (signal power is >> 1e-12)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        # v1 unchanged: all fault frequencies come from t2w_base.fault_orders()
        # through t2w_base.templates(), evaluated at this rpm.
        self.base = HandNet(rpm)
        self.orders = fault_orders()   # kept for inspection / geometry changes
        self.K = len(BANDS)
        for p in self.parameters():
            p.requires_grad_(False)

    def band_kurtosis(self, x):
        # Reuse v1's band-pass filter bank (even channels = +h_k).
        v = self.base.fb(x)[:, 0::2, :]                 # (B, K, WIN-TAPS+1)
        m2 = v.pow(2).mean(dim=-1)
        m4 = v.pow(4).mean(dim=-1)
        return m4 / (m2 * m2 + EPS)                     # (B, K)

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)      # sc: (B, 3) = IR, B, OR
        kurt = self.band_kurtosis(x).max(dim=1).values  # most impulsive band
        imp = ((kurt - K0) / (K1 - K0)).clamp(0.0, 1.0)  # I in [0, 1]
        race = torch.maximum(sc[:, 0], sc[:, 2])
        gate = (race < RACE_GATE).to(imp.dtype)       # 1 only if no race line >= TAU
        b_imp = imp * (TAU + M) * gate
        b = torch.maximum(sc[:, 1], b_imp)
        out = torch.stack([out[:, 0], out[:, 1], b, out[:, 3]], dim=1)
        if return_scores:
            return out, torch.stack([sc[:, 0], b, sc[:, 2], kurt], dim=1)
        return out
