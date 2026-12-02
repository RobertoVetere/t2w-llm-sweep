"""iter1: v1 (HandNet, envelope-spectrum line detector) + an impulsiveness (kurtosis) branch for ball faults.

Why: a ball fault is not a clean line at BSF (slip, cage modulation, load-zone modulation make it smeared),
so the v1 line detectors stay under TAU.  But any rolling-element defect produces repetitive impacts that
ring the structure resonances: band-passed signal becomes heavy-tailed (kurtosis >> 3), whereas healthy
noise-like vibration is near-Gaussian (kurtosis ~ 3).  Race faults are told apart because they put a
sharp periodic line at BPFO/BPFI (already scored by v1); impulsive WITHOUT a race line => ball.
All fault frequencies still come from t2w_base.fault_orders() via HandNet.
"""
import torch
import t2w_base
from t2w_base import HandNet, TAU

K_GAUSS = 3.0      # kurtosis of a Gaussian signal: healthy reference
K_LO = 2 * K_GAUSS  # 6: ramp starts at twice the Gaussian kurtosis (clearly heavy tailed)
K_HI = 3 * K_GAUSS  # 9: ramp saturates (strong impulsiveness)
NB_KURT = 4         # bands 1-16 kHz (resonance range); the 16-22 kHz band is mostly sensor noise floor
B_MARGIN = 1.0      # impulsive evidence lifts B at most 1 logit above the Normal constant TAU
TIE = 0.5           # B evidence sits 0.5 below the Normal constant when ramp=0, so Normal wins ties
E = 1e-12


class Net(HandNet):
    def __init__(self, rpm):
        super().__init__(rpm)
        _ = t2w_base.fault_orders()  # geometry is consumed inside HandNet (templates()); kept explicit

    def band_kurtosis(self, x):
        y = self.fb(x)[:, 0:2 * NB_KURT:2, :]            # linear band-passed signal (+h channels)
        y = y - y.mean(-1, keepdim=True)
        m2 = (y ** 2).mean(-1)
        m4 = (y ** 4).mean(-1)
        return m4 / (m2 ** 2 + E)                        # (B, NB_KURT)

    def forward(self, x):
        out, sc = super().forward(x, return_scores=True)  # sc: (B, 3) line scores IR, B, OR (max over bands)
        k = self.band_kurtosis(x).max(dim=1).values
        ramp = torch.clamp((k - K_LO) / (K_HI - K_LO), 0.0, 1.0)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        # a race line above TAU cancels the impulsive-ball evidence one-for-one: race wins once race > TAU + ramp*B_MARGIN/2
        b_imp = TAU - TIE + (TIE + B_MARGIN) * ramp - torch.relu(race - TAU)  # TIE: no ties with Normal when not impulsive
        out = out.clone()
        out[:, 2] = torch.maximum(out[:, 2], b_imp)
        return out
