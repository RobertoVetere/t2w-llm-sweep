"""iter2: v1 (envelope-spectrum template matching) + impulsiveness detector for ball faults,
with the impulsiveness alarm level set from a physical bound on non-impulsive vibration.

Physics (unchanged from iter1)
------------------------------
A spalled ball does not strike the races with a clean period (spin-axis wander, the defect only
touches a race when it faces it, the ball enters/leaves the load zone at cage speed FTF), so its
envelope spectrum is smeared and v1's lines at 2xBSF / 4xBSF / BSF rarely stand out.  What the
defect cannot hide is impulsiveness, measured scale-free by the excess kurtosis of each
band-passed signal:  kappa_k = E[y_k^4] / E[y_k^2]^2 - 3   (stationary Gaussian vibration -> 0).

B logit = max(v1 ball-line score, ZC * min(1, kappa_max / KAPPA0)); IR, OR, Normal are v1's.
ZC = sqrt(2 ln F) is the chance-level height of the tallest bin of a featureless z-scored
envelope spectrum: race lines must beat chance (score > ZC) to keep priority over the
impulsiveness verdict, which is what v1 relies on for genuine IR/OR faults.

What changes in iter2: WHERE the impulsiveness evidence crosses the alarm level TAU
---------------------------------------------------------------------------------
iter1 put the crossing at kappa = 2.52 (from a burst duty cycle d = 0.5), an arbitrary point
between "Gaussian" and "fully impulsive".  iter2 asks instead: how much kurtosis can a sound
machine produce WITHOUT any impacts?  The non-impulsive mechanism that raises kurtosis is slow
amplitude modulation of the broadband (Gaussian) vibration by the rotating shaft (unbalance,
misalignment, load variation over a revolution).  Gaussian noise with envelope a(t)=1+m cos(wt):
    kurtosis = 3 E[a^4] / E[a^2]^2,  E[a^2] = 1 + m^2/2,  E[a^4] = 1 + 3 m^2 + 3 m^4 / 8.
M_SHAFT = 0.5 (amplitude swinging 3:1, power ~9.5 dB, over every revolution) is taken as the
strongest shaft-rate modulation a sound machine shows; it gives kappa_AM = 1.20.  Anything more
impulsive than that cannot be explained by smooth modulation and needs impacts, so the alarm
level is KAPPA_ALARM = kappa_AM(M_SHAFT), and the ramp slope follows:
    KAPPA0 = KAPPA_ALARM * ZC / TAU   (so B evidence == TAU exactly at kappa == KAPPA_ALARM).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, FGRID, TAU, BANDS, WIN, TAPS  # noqa: F401

# Chance-level max z of a featureless z-scored envelope spectrum with F bins (Gaussian extreme value).
ZC = math.sqrt(2.0 * math.log(len(FGRID)))

# Strongest shaft-rate amplitude modulation index attributed to a sound machine (3:1 amplitude swing).
M_SHAFT = 0.5


def kappa_am(m):
    """Excess kurtosis of Gaussian noise amplitude-modulated by 1 + m cos(wt) (no impacts)."""
    e2 = 1.0 + m * m / 2.0
    e4 = 1.0 + 3.0 * m * m + 3.0 * m ** 4 / 8.0
    return 3.0 * e4 / (e2 * e2) - 3.0


KAPPA_ALARM = kappa_am(M_SHAFT)          # = 1.20: above this, impacts are needed to explain the tails
KAPPA0 = KAPPA_ALARM * ZC / TAU          # ramp scale so that impulsiveness evidence = TAU at KAPPA_ALARM
EPS = 1e-12                              # numerical guard only (signal powers are many orders larger)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.rpm = float(rpm)
        # All fault frequencies come from the bearing geometry via t2w_base.fault_orders(); HandNet
        # builds its BPFI / BSF / BPFO templates from the same function.
        self.orders = fault_orders()
        self.v1 = HandNet(rpm)
        K = len(BANDS)
        # 1x1 conv selecting the "+h" channel of each band pair of v1's filter bank (no new filters).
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
        out, sc = self.v1(x, return_scores=True)           # v1 logits and class scores (IR, B, OR)
        kap = self.kurtosis(x)                             # (B, K)
        kmax = kap.max(dim=1).values                       # most impulsive band
        b_imp = ZC * torch.clamp(kmax / KAPPA0, 0.0, 1.0)  # impulsiveness evidence, capped at chance level ZC
        logits = out.clone()
        logits[:, 2] = torch.maximum(out[:, 2], b_imp)
        if return_parts:
            return logits, dict(v1=out, kappa=kap, b_imp=b_imp)
        return logits
