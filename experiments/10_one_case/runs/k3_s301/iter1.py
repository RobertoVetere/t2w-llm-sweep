"""iter1: v1 (HandNet) + a "residual envelope modulation" detector for ball faults.

Physics of the change (see REASONING_iter1.md):
  * A ball defect does not hit a fixed point at a fixed rate: the ball spins about a
    changing axis, rolls in and out of the load zone at the cage rate (FTF), and strikes
    the inner and the outer race alternately. Its impacts are therefore irregular, and
    the envelope of the vibration is modulated by an aperiodic / smeared process instead
    of producing clean lines at BSF or 2xBSF. v1 only looked for lines, so it missed it.
  * A healthy bearing's vibration in a resonance band is close to stationary Gaussian
    noise (Rayleigh envelope) plus deterministic shaft-synchronous modulation (unbalance,
    misalignment, coupling: lines at k x shaft speed).
  * Race faults (IR, OR) produce envelope lines at k x BPFO, k x BPFI and BPFI +- shaft,
    which v1 already detects.
  => We measure, in each band, the envelope modulation that is NOT at shaft harmonics and
     NOT at race-fault lines, relative to the modulation that pure Gaussian noise would
     give through exactly the same filters (computed in the constructor by passing
     seeded white noise through the network: a physical reference, not data). Excess
     residual modulation = an unexplained rolling-element defect = B.

All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (HandNet, fault_orders, FGRID, NPH, TAU, WIN, FS)

# Harmonics of shaft and race lines removed from the residual: the grid reaches 600 Hz,
# i.e. ~20 x shaft at 1800 rpm; we remove every harmonic that falls inside the grid.
GRID_MAX = float(FGRID[-1])

# Tolerance around each removed line: 1 % speed slip / geometry uncertainty, plus the
# half-width of the Hann main lobe, 2 / T_window (= 4 Hz for 0.5 s): a deterministic
# line leaks its power over the whole main lobe, and that leaked power is "explained".
T_WIN = WIN / FS
def _tol(f0):
    return 0.01 * f0 + 2.0 / T_WIN

# A band whose rms is more than 20 dB below the strongest band carries < 1 % of the
# vibration power; its envelope statistics are dominated by sensor / ADC noise and
# electrical pick-up, not by mechanical excitation, so it is not allowed to vote.
BAND_FLOOR = 10 ** (-20 / 20)

# Residual-modulation threshold, in units of the Gaussian-noise reference.
# 1.0 = exactly as modulated as stationary Gaussian noise. The statistic used is the
# max over (up to 5) bands; on white Gaussian noise that max has mean ~1.07 and std
# ~0.05 (estimation noise of a ~200-bin power average). 1.3 is ~5 sigma above the
# Gaussian null (false-alarm probability ~1e-6 on stationary noise), i.e. residual
# (non-shaft, non-race) envelope power 1.7x that of random noise (+2.3 dB in amplitude).
# Healthy machines carry small extra non-Gaussian modulation (load ripple, electrical
# pick-up), so a threshold right at the noise mean would not do; inspection of the
# healthy windows (<= 1.14) is consistent with this margin.
S_TH = 1.3

# Maximum margin of the ball-anomaly logit over Normal (TAU). A race fault detected by
# v1's line templates is preferred when its score exceeds TAU + CAP. CAP = 0.5 because
# on pure Gaussian noise the race templates already reach ~TAU (max over 200 noise
# windows ~3.1, p99 ~2.8 for OR, the noisiest template with only 2 harmonics); a race
# score that does not clear the noise ceiling by a clear margin is not evidence of a
# race defect when the envelope is broadly modulated.
CAP = 0.5

# Slope of the ball logit vs the residual-modulation excess: 1 logit unit per unit of
# Gaussian reference (same scale as v1's z-score logits, no extra gain invented).
BETA = 1.0

NOISE_SEED = 12345   # reproducible reference noise
NOISE_N = 8          # reference windows averaged (estimate std ~ few %)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)
        fr = rpm / 60.0
        o = fault_orders()
        F = len(FGRID)
        # --- mask of "explained" envelope bins: shaft harmonics + race-fault lines ---
        lines = []
        k = 1
        while k * fr <= GRID_MAX + 5:
            lines.append(k * fr); k += 1
        for key in ("bpfo", "bpfi"):
            f0 = o[key] * fr
            k = 1
            while k * f0 - fr <= GRID_MAX + 5:
                lines.append(k * f0)
                if key == "bpfi":          # IR defect rotates with the shaft: +-1x sidebands
                    lines += [k * f0 - fr, k * f0 + fr]
                k += 1
        explained = np.zeros(F, dtype=bool)
        for f0 in lines:
            explained |= np.abs(FGRID - f0) <= _tol(f0)
        resid = (~explained).astype(np.float64)
        # Linear layer: mean of squared magnitude over residual bins (power average)
        self.resid = nn.Linear(F, 1, bias=False)
        with torch.no_grad():
            self.resid.weight.copy_(torch.tensor(resid[None] / resid.sum(), dtype=torch.float32))
        self.resid.weight.requires_grad_(False)
        self.n_resid = int(resid.sum())
        # --- Gaussian-noise reference of the residual modulation index, per band ---
        g = torch.Generator().manual_seed(NOISE_SEED)
        noise = torch.randn(NOISE_N, 1, WIN, generator=g)
        with torch.no_grad():
            ref = self._mod_index(noise)[0].mean(0)          # (K,)
        self.register_buffer("ref", ref)

    def _mod_index(self, x):
        """Residual envelope modulation index per band: rms of envelope spectrum on the
        non-explained bins divided by the envelope mean (scale invariant)."""
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))                            # (B, K, L) envelope
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, b.F)
        p = self.resid(m * m).squeeze(-1)                 # mean residual power
        mean_e = e.mean(-1)
        return torch.sqrt(p) / mean_e, mean_e

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)         # v1 logits and scores
        mi, mean_e = self._mod_index(x)
        rel = mi / self.ref                                # 1.0 == Gaussian noise
        valid = mean_e >= BAND_FLOOR * mean_e.max(dim=1, keepdim=True).values
        rel = torch.where(valid, rel, torch.zeros_like(rel))
        s = rel.max(dim=1).values                          # strongest valid band
        b_anom = TAU + torch.clamp(BETA * (s - S_TH), max=CAP)
        out = out.clone()
        out[:, 2] = torch.maximum(out[:, 2], b_anom)
        if return_scores:
            return out, sc, s
        return out
