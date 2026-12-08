"""iter1: HandNet v1 with a non-diluted ball-fault channel.

Field error: a ball (B) fault was not reported as B. In v1 the B score is a
weighted MEAN of the z-scores at 2xBSF, 4xBSF and BSF (weights 1, 1, 0.5),
so a ball fault that shows only one clear line (typical: the defect touches
the races only while its spin axis lets it, and ball slip smears the line)
needs z > 7.5 at 2xBSF to pass TAU = 3. IR and OR are left exactly as in v1.

Change (B only):
  alt_B = max over bands of max(z near 2xBSF, z near 4xBSF), with a wider
          slip tolerance (2 % + 1 Hz) than the race lines (1 % + 1 Hz).
  B     = max(v1 B score, alt_B)
Everything else (filter bank, envelope, Fourier, z-score, IR, OR, Normal = TAU)
comes unchanged from t2w_base.HandNet.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import HandNet, FGRID, fault_orders

# Ball slip tolerance. A ball's spin rate depends on the real contact angle and on
# its wandering spin axis; it deviates from the kinematic BSF more than the race
# passing frequencies do (1-3 % is the usual range quoted for rolling elements).
# Race lines in v1 use 1 % + 1 Hz; ball lines get 2 % + 1 Hz (1 Hz = half the
# 2 Hz resolution of a 0.5 s window).
BALL_REL_TOL = 0.02
BALL_ABS_TOL = 1.0


def ball_lines():
    """Ball lines used by the non-diluted channel (multiples of shaft speed).
    2xBSF: the defect strikes inner and outer race once each per spin revolution,
    so 2xBSF is the primary ball line; 4xBSF is its harmonic. 1xBSF is NOT used
    here: it lies within ~0.06 orders of BPFI - 3x shaft (an IR sideband), so a
    max-based score on it would let IR faults leak into B. It stays in the v1 mean."""
    o = fault_orders()
    return [2 * o["bsf"], 4 * o["bsf"]]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)          # v1, all weights from physics formulas
        fr = rpm / 60.0
        F = len(FGRID)
        slots = []
        for mult in ball_lines():
            f0 = mult * fr
            tol = BALL_REL_TOL * f0 + BALL_ABS_TOL
            slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
        S = max(len(s) for s in slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.S, self.nb = S, len(slots)
        self.bgather = nn.Linear(F, len(slots) * S, bias=False)
        with torch.no_grad():
            self.bgather.weight.copy_(torch.tensor(G, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                             # x: (B, 1, 24000)
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        Bn, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(Bn * K, 1, -1), 8, 8).view(Bn, K, b.F)
        zs = b.norm(m)                                # z-scored envelope spectrum per band
        # v1 path (unchanged)
        g = b.slotmax(b.gather(zs).view(Bn * K, 1, -1)).view(Bn, K, b.nh)
        sc = b.harm(g).max(dim=1).values              # (B, 3): IR, B, OR as in v1
        # new ball path: strongest single ball line, best band
        gb = self.bgather(zs).view(Bn * K, 1, -1)
        gb = nn.functional.max_pool1d(gb, self.S, self.S)            # best bin per line
        gb = nn.functional.max_pool1d(gb, self.nb, self.nb)          # best line
        alt_b = gb.view(Bn, K).max(dim=1).values                     # best band
        sc = torch.stack([sc[:, 0], torch.maximum(sc[:, 1], alt_b), sc[:, 2]], dim=1)
        return b.head(sc)                             # Normal logit = TAU = 3
