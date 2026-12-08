"""iter1: v1 (t2w_base.HandNet) + inner-race (IR) and outer-race (OR) detectors.

The front end (band-pass bank -> rectification -> envelope -> Fourier -> z-score
per band) and the ball (B) branch are taken unchanged from v1, so B and Normal
behaviour is identical to v1 except where an IR/OR score now exceeds them.

New rule for IR and OR ("primary line + corroboration"):
    score = max over bands of  min( z(primary line), 2 * z(corroborating evidence) )
so a class reaches the alarm threshold TAU only if its primary envelope line has
z >= TAU AND an independent second signature of the same defect mechanism has
z >= TAU/2 in the same band.
  IR: primary = BPFI. Corroboration = shaft-rate modulation of the impulse train
      (the defect rotates with the inner ring through the load zone once per
      revolution) seen as the 1x envelope line or the BPFI +/- 1x sidebands.
  OR: primary = BPFO. Corroboration = 2xBPFO (the defect is fixed in the load
      zone, impacts are sharp and unmodulated, so the impulse train has strong
      harmonics).
Requiring two coincident lines keeps the false-alarm rate low: an isolated
machine tone (e.g. the ~115 Hz line seen in healthy windows) can match one
frequency but not the pair.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import HandNet, fault_orders, FGRID, TAU, NPH

# Physical argument for the factor 2: corroborating evidence only needs to be
# above half the alarm threshold (z >= TAU/2 = 1.5); with independent noise in
# two bins the joint false-alarm probability is roughly the product of the two
# tail probabilities, which is already below that of a single z >= TAU line.
CORR_GAIN = 2.0


def _bins(f0):
    # Same tolerance as v1: 1 % of the line (speed estimate / slip error)
    # plus 1 Hz (grid spacing of the envelope spectrum).
    tol = 0.01 * f0 + 1.0
    idx = np.where(np.abs(FGRID - f0) <= tol)[0]
    if len(idx) == 0:          # line outside the 5-600 Hz grid: nearest bin
        idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])
    return idx


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)            # v1: front end + B branch, unchanged
        fr = rpm / 60.0
        o = fault_orders()
        # Lines (in Hz) used by the new detectors, all derived from fault_orders().
        lines = [
            o["bpfi"] * fr,                 # 0 IR primary
            fr,                             # 1 IR corr: 1x shaft modulation
            (o["bpfi"] - 1.0) * fr,         # 2 IR corr: lower sideband
            (o["bpfi"] + 1.0) * fr,         # 3 IR corr: upper sideband
            o["bpfo"] * fr,                 # 4 OR primary
            2.0 * o["bpfo"] * fr,           # 5 OR corr: 2nd harmonic
        ]
        slots = [_bins(f) for f in lines]
        S = max(len(s) for s in slots)
        self.S, self.nl = S, len(lines)
        F = len(FGRID)
        G = np.zeros((self.nl * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # one-hot, pad by repeating
        self.gather = nn.Linear(F, self.nl * S, bias=False)
        with torch.no_grad():
            self.gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def _zspec(self, x):
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, b.F)
        return b.norm(m)                                 # (B, K, F) z-score per band

    def forward(self, x):
        b = self.base
        zs = self._zspec(x)
        B, K, _ = zs.shape
        # v1 B branch, untouched
        g = b.slotmax(b.gather(zs).view(B * K, 1, -1)).view(B, K, b.nh)
        sc = b.harm(g).max(dim=1).values                 # (B, 3): [unused, B, unused]
        # new lines: max z inside each line's tolerance window
        L = nn.functional.max_pool1d(self.gather(zs).view(B * K, 1, -1), self.S, self.S)
        L = L.view(B, K, self.nl)

        def vmin(a, c):                                  # min(a, c) = a - relu(a - c)
            return a - torch.relu(a - c)

        ir_corr = L[..., 1:4].max(dim=-1).values
        ir = vmin(L[..., 0], CORR_GAIN * ir_corr).max(dim=1).values
        orr = vmin(L[..., 4], CORR_GAIN * L[..., 5]).max(dim=1).values
        # Logits: Normal = constant TAU (as v1); B as v1; IR and OR are z-scale scores
        # directly comparable with TAU.
        normal = torch.full_like(ir, TAU)
        return torch.stack([normal, ir, sc[:, 1], orr], dim=1)
