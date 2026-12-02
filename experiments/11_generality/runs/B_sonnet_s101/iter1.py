"""iter1: v1 (envelope-spectrum fault lines) + impulsiveness (band kurtosis) evidence for ball faults.
Fault frequencies all come from t2w_base.fault_orders() via HandNet (unchanged)."""
import math
import numpy as np, torch, torch.nn as nn
from t2w_base import HandNet, BANDS, TAU, fault_orders  # fault_orders: geometry source (used by HandNet templates)

# Structural-resonance bands where impacts ring: the two lowest bands (1-3, 3-6 kHz). Higher bands hold
# mostly sensor/electrical noise whose kurtosis is not diagnostic (healthy 6-10 kHz band is sub-Gaussian, 1.7).
IMP_BANDS = [0, 1]
# Gaussian noise has kurtosis 3 (a healthy bearing is near-Gaussian). Impulsive faults give >> 3.
# Threshold = 2 x Gaussian = 6: a conventional "clearly impulsive" level, with margin above healthy spread (~3-3.7 observed).
K0 = 6.0
GAIN = 1.0      # one logit unit per e-fold of kurtosis above K0 (natural log -> scale-free, no fitted slope)
SUPPRESS = 5.0  # if a race (IR/OR) line score already exceeds TAU, the periodic evidence owns the decision:
                # impulsiveness (generic) is strongly demoted so IR/OR behaviour of v1 is preserved.


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)
        K = len(BANDS)
        # signed band signal b_k = relu(+h*x) - relu(-h*x) = h*x  (undo the rectifier pair)
        self.signed = nn.Conv1d(2 * K, len(IMP_BANDS), 1, bias=False)
        w = np.zeros((len(IMP_BANDS), 2 * K, 1))
        for j, k in enumerate(IMP_BANDS):
            w[j, 2 * k, 0], w[j, 2 * k + 1, 0] = 1.0, -1.0
        with torch.no_grad():
            self.signed.weight.copy_(torch.tensor(w, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        out, sc = self.base(x, return_scores=True)          # sc: (B,3) IR,B,OR line scores
        b = self.signed(torch.relu(self.base.fb(x)))         # (B, nb, T) band-passed signals
        m2 = (b ** 2).mean(-1)
        m4 = (b ** 4).mean(-1)
        kurt = m4 / (m2 ** 2 + 1e-12)                        # 3 for Gaussian
        imp = torch.relu(torch.log(kurt.max(dim=1).values / K0)) * GAIN
        race = torch.maximum(sc[:, 0], sc[:, 2])
        b_imp = TAU + imp - SUPPRESS * torch.relu(race - TAU)
        # ball logit: max of v1 line evidence and impulsiveness evidence (only fires when kurt > K0)
        bl = torch.where(imp > 0, torch.maximum(out[:, 2], b_imp), out[:, 2])
        return torch.stack([out[:, 0], out[:, 1], bl, out[:, 3]], dim=1)
