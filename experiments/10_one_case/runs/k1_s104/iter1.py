"""iter1: v1 (HandNet, envelope-spectrum templates) + an impulsiveness branch for ball faults.

Physics of the change
---------------------
A spalled ball does not hit the races at a clean, steady period: the defect only touches a race when
the ball's spin brings it into the load path, the ball also slides/rolls inside the cage pocket, and the
contact alternates inner race / outer race.  The result is a train of sharp resonance-exciting impacts
whose timing is irregular, so the envelope spectrum shows little or nothing at BSF / 2xBSF (exactly what
the failing window shows: z(BSF)=2.1, z(2xBSF)=-0.4), while the time signal in the resonance bands is
strongly impulsive.  Impulsiveness is measured by the kurtosis of the band-passed signal:
  K = E[s^4] / E[s^2]^2   (= 3 for Gaussian noise, scale-invariant, so it transfers between machines).

Decision logic (all thresholds stated below):
  * IR / OR logits: unchanged from v1 (periodic envelope lines at BPFI / BPFO).
  * B logit = max( v1 envelope score at BSF harmonics,
                   TAU + M_IMP * (2 imp - 1) - G_EXPL * relu(max(sIR, sOR) - TAU) )
    where imp in [0,1] says "the vibration is made of impacts", and the last term removes that evidence
    when a race-defect periodicity already explains the impacts (inner/outer race faults are impulsive too).
  * Normal logit: TAU (unchanged).
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import HandNet, fault_orders, TAU, BANDS  # noqa: F401  (fault_orders used by HandNet's templates)

# Kurtosis of Gaussian noise; a healthy, broadband-noise-dominated bearing sits here.
K_GAUSS = 3.0
# Start of the "impulsive" ramp: Gaussian + 2.  Healthy machinery noise is not perfectly Gaussian
# (mixtures of a few sources, slight amplitude modulation by shaft rotation); a +2 margin is the usual
# condition-monitoring rule of thumb (kurtosis > ~5 = early bearing damage).
K_LO = K_GAUSS + 2.0
# End of the ramp: noise that is "on" only a fraction D of the time (impacts) has kurtosis ~ 3/D, so
# K = 8 means energy concentrated in < ~40% of the window: unambiguously impact-dominated.
K_HI = 8.0
# Bands where impacts excite structural resonances (1-16 kHz).  The 16-22 kHz band is close to the
# anti-alias edge of a 48 kHz acquisition and dominated by sensor/electrical noise, so it is excluded.
IMP_BANDS = [k for k, (lo, hi) in enumerate(BANDS) if hi <= 16000]
# The impulsive-ball logit runs from TAU - M_IMP (imp = 0, clearly below Normal, no ties) to TAU + M_IMP
# (imp = 1): one z-unit, the same scale as the envelope z-scores ("as convincing as a line 1 sigma above
# the alarm threshold").  It crosses Normal at the ramp midpoint K = (K_LO + K_HI)/2 = 6.5.
M_IMP = 1.0
# Explanation gate: each z-unit by which an IR/OR line exceeds TAU removes G_EXPL units of the
# unexplained-impulse evidence.  With G_EXPL = 10, an IR/OR score above TAU + M_IMP/(1+G_EXPL) ~ TAU+0.09
# beats the impulsive-ball logit, so v1's IR/OR decisions are preserved almost exactly.
G_EXPL = 10.0
EPS = 1e-12


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = HandNet(rpm)                 # fault frequencies come from t2w_base.fault_orders()
        self.imp_bands = IMP_BANDS
        for p in self.parameters():
            p.requires_grad_(False)

    def impulsiveness(self, x):
        a = self.v1.absum(torch.relu(self.v1.fb(x)))      # |band-passed signal|, (B, K, T)
        a = a[:, self.imp_bands, :]
        m2 = (a ** 2).mean(-1)
        m4 = (a ** 4).mean(-1)
        kurt = m4 / (m2 ** 2 + EPS)                         # (B, K')
        kmax = kurt.max(dim=1).values                       # most impulsive resonance band
        imp = torch.clamp((kmax - K_LO) / (K_HI - K_LO), 0.0, 1.0)
        return imp, kurt

    def forward(self, x, return_scores=False):
        out_v1, sc = self.v1(x, return_scores=True)          # sc: (B, 3) = IR, B, OR envelope scores
        imp, kurt = self.impulsiveness(x)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        b_imp = TAU + M_IMP * (2.0 * imp - 1.0) - G_EXPL * torch.relu(race - TAU)
        b = torch.maximum(out_v1[:, 2], b_imp)
        out = torch.stack([out_v1[:, 0], out_v1[:, 1], b, out_v1[:, 3]], dim=1)
        return (out, sc, kurt) if return_scores else out
