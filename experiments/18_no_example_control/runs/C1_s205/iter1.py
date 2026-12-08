"""iter1: v1 (t2w_base.HandNet) + a 'driven resonance without race lines' path for ball faults.

Physics of the change (see REASONING_iter1.md):
  * A ball defect hits the inner and the outer race alternately while the ball spins about an
    axis that keeps wandering, and the ball enters/leaves the load zone with the cage. The impacts
    are therefore not phase-locked to a stable rate: they pump energy into a structural resonance
    of the housing (kHz range) but leave weak, smeared lines in the envelope spectrum. v1 only looks
    at envelope lines, so it misses this.
  * Healthy machinery spreads its vibration energy over several sources (shaft orders, several
    resonances, broadband noise). A defect that drives one resonance concentrates most of the
    energy of the whole signal in one band about an octave wide.
  * Race faults (IR/OR) also drive resonances, but they do produce clean envelope lines at
    BPFI/BPFO, which v1 already detects. So the new evidence is credited to the ball only when no
    race line is detected (the resonance is then left unexplained by the races).
All fault frequencies still come from t2w_base.fault_orders() through t2w_base.templates().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import HandNet, fault_orders, templates, FS, TAPS, TAU, BANDS

# Energy bands: the v1 bands plus bands centred on every v1 band edge (geometric mid-points of the
# neighbouring bands). A resonance sitting on a v1 edge (e.g. 3 kHz) would otherwise be split in two
# halves and never look concentrated. Derived from BANDS, not chosen per case.
def energy_bands():
    eb = list(BANDS)
    for (lo1, hi1), (lo2, hi2) in zip(BANDS[:-1], BANDS[1:]):
        c1 = np.sqrt(lo1 * hi1)          # geometric centre of the lower band
        c2 = np.sqrt(lo2 * hi2)          # geometric centre of the upper band
        eb.append((float(c1), float(c2)))  # band straddling the shared edge hi1 == lo2
    return eb

# Threshold: a single ~octave band holding at least HALF of the total vibration power means one
# resonance dominates every other source in the machine. This is the "majority" criterion; it is
# a physical round number, not tuned (healthy windows we inspected sit around 1/3).
FRAC0 = 0.5
# Cap: the resonance path may only beat the constant Normal logit (TAU) by one z-unit, so any race
# fault whose envelope lines reach z > TAU + 1 keeps its own class exactly as in v1.
CAP = TAU + 1.0
# Inhibition: each z-unit of race-line evidence above TAU removes BETA logit units from the
# resonance path. BETA = TAU / (CAP - TAU): a race score that reaches the cap margin (TAU + 1)
# removes a full TAU, i.e. the resonance is then considered entirely explained by the race fault.
BETA = TAU / (CAP - TAU)


def unit_gain_bandpass(lo, hi, n=TAPS):
    """Same windowed-sinc band-pass as v1, scaled to unit gain at the band's geometric centre,
    so that output power / input power = fraction of the input power inside the band."""
    t = np.arange(n) - (n - 1) / 2
    lp = lambda fc: 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    fc = np.sqrt(lo * hi)
    g = np.abs(np.sum(h * np.exp(-2j * np.pi * fc / FS * np.arange(n))))
    return h / g


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)                 # v1 unchanged: envelope-line detector
        eb = energy_bands()
        self.NE = len(eb)
        self.efb = nn.Conv1d(1, self.NE, TAPS, bias=False)
        w = np.zeros((self.NE, 1, TAPS))
        for k, (lo, hi) in enumerate(eb):
            w[k, 0] = unit_gain_bandpass(lo, hi)[::-1]
        with torch.no_grad():
            self.efb.weight.copy_(torch.tensor(w, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def resonance_fraction(self, x):
        x = x - x.mean(dim=-1, keepdim=True)
        y = self.efb(x)                                       # (B, NE, L)
        pb = (y ** 2).mean(dim=-1)                            # band power
        h = (TAPS - 1) // 2
        pt = (x[..., h:x.shape[-1] - h] ** 2).mean(dim=-1)    # total power over the same samples
        return (pb / (pt + 1e-12)).max(dim=1).values          # (B,) largest single-band fraction

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)            # sc: (B, 3) = IR, B, OR line scores
        frac = self.resonance_fraction(x)
        # Resonance score in logit units: equals TAU exactly when one band holds FRAC0 of the power.
        r = TAU * frac / FRAC0
        r = torch.clamp(r, max=CAP)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        r = r - BETA * torch.relu(race - TAU)                 # explained by a detected race fault
        b = torch.maximum(out[:, 2], r)
        out = torch.stack([out[:, 0], out[:, 1], b, out[:, 3]], dim=1)
        return (out, frac) if return_scores else out
