"""iter1: v1 (HandNet) + a spectral-kurtosis path for faults that are impulsive but not periodic.

Physics of the change (see REASONING_iter1.md):
- v1 only looks at the *periodic* part of the envelope (z-scored envelope spectrum at the
  kinematic fault orders). A rolling-element (ball) fault is the classic case where that
  periodic signature is weak or smeared: the ball spins about a wandering axis, the defect
  only strikes a race when it faces it, it enters/leaves the load zone at the cage rate and the
  balls slip, so the impacts are not phase-locked to BSF (Randall & Antoni 2011).
- What a defect always does is make the vibration in the structural resonance bands
  non-Gaussian (bursts). The kurtosis of a band-passed signal (spectral kurtosis, Antoni) is
  3 for stationary Gaussian vibration and rises with transients. It is scale invariant, so it
  does not depend on sensor gain, speed or machine size.
- Rule added: if some band with real vibration energy shows excess kurtosis, and v1 found no
  IR/OR periodic signature above its own threshold TAU, the fault is declared B (impulsive but
  not kinematically periodic -> ball). When v1 declares IR or OR, the new path is muted, so v1's
  IR/OR behaviour is preserved exactly.
"""
import torch
import torch.nn as nn
import t2w_base
from t2w_base import HandNet, fault_orders, TAU, WIN, TAPS, BANDS, FS

# Kurtosis of a zero-mean stationary Gaussian signal (any band): E[y^4]/E[y^2]^2 = 3.
K_GAUSS = 3.0
# Detection threshold on excess kurtosis. Sampling std of a kurtosis estimate from N independent
# samples is sqrt(24/N). A band of width >= 2 kHz over 0.5 s gives N_eff = 2*B*T >= 2000, so
# std <= 0.11; an excess of 1.0 is ~9 sigma above Gaussian noise and above what steady tonal
# components (gear mesh, shaft harmonics, which make kurtosis < 3) can produce.
KEX0 = 1.0
# Bands whose power is below 1 % of the strongest band (-20 dB) are at the sensor/electronics
# noise floor; their kurtosis reflects electrical spikes, not mechanics, so they are ignored.
FLOOR_SHARE = 0.01
# Penalty that removes a sub-floor band from the max (any value >> plausible excess kurtosis).
FLOOR_PENALTY = 100.0
# Half-width of the soft step around KEX0, in kurtosis units: the B logit moves from TAU-0.5
# (below Normal's TAU) to TAU+0.5 (above it); 0.5 is ~5 sigma of the estimate, so the step is sharp
# relative to estimation noise while keeping the logit bounded.
HALF = 0.5
# Gate: when v1's IR or OR score exceeds TAU, v1 has found the kinematic period of a race
# fault, which is stronger evidence than a non-periodic kurtosis rise. Slope 1e3 means that for
# any IR/OR margin above 0.5/1e3 the anomaly path drops below the race score -> v1 decision kept.
GATE = 1e3


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        _ = fault_orders()          # fault frequencies all come from t2w_base.fault_orders()
        self.v1 = HandNet(rpm)      # (via t2w_base.templates()); no frequency is hard-coded here
        self.K = len(BANDS)
        for p in self.parameters():
            p.requires_grad_(False)

    def spectral_kurtosis(self, x):
        """Kurtosis of each band-passed signal, using v1's own filter bank (same bands)."""
        a = self.v1.absum(torch.relu(self.v1.fb(x)))   # |band-passed signal|, (B, K, T)
        p2 = (a ** 2).mean(dim=2)                       # band power
        p4 = (a ** 4).mean(dim=2)
        kurt = p4 / (p2 ** 2 + 1e-30)
        return kurt, p2

    def forward(self, x):
        logits, sc = self.v1(x, return_scores=True)     # sc: (B, 3) = IR, B, OR scores
        kurt, p2 = self.spectral_kurtosis(x)
        share = p2 / (p2.max(dim=1, keepdim=True).values + 1e-30)
        # below-floor bands get a large penalty so they cannot win the max
        kex = kurt - K_GAUSS - FLOOR_PENALTY * torch.relu(1.0 - share / FLOOR_SHARE)
        kex_max = kex.max(dim=1).values                 # best band (kurtogram idea)
        race = torch.maximum(sc[:, 0], sc[:, 2])        # strongest IR/OR periodic evidence
        b_anom = TAU + torch.clamp(kex_max - KEX0, -HALF, HALF) - GATE * torch.relu(race - TAU)
        out = logits.clone()
        out[:, 2] = torch.maximum(logits[:, 2], b_anom)
        return out
