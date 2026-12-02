"""iter1: v1 (IR, B detectors unchanged) + outer-race detector on the envelope spectrum at BPFO."""
import numpy as np
import torch, torch.nn as nn
import t2w_base as T
from t2w_base import HandNet, FGRID, NPH, fault_orders

# OR template: harmonics of BPFO (order from fault_orders(), never hard-coded).
# Outer-race defect is fixed in the load zone -> impacts at BPFO, un-modulated by shaft speed, so no
# +-1x sidebands (unlike IR). Fundamental weighted 0.8; 2xBPFO 0.2 (only supporting: the
# fundamental dominates for a fixed-zone defect with decaying harmonics). Weights sum to 1 so the
# score is in z-score units, comparable with TAU=3 (Normal logit) as for IR/B.
OR_TPL = lambda o: [(o["bpfo"], 0.8), (2 * o["bpfo"], 0.2)]


class Net(HandNet):
    def __init__(self, rpm):
        super().__init__(rpm)
        fr = rpm / 60.0
        o = fault_orders()
        tpl = OR_TPL(o)
        F = len(FGRID)
        # same bin selection rule as v1: tolerance 1% of f0 + 1 Hz, max over the slot
        slots = []
        for mult, _ in tpl:
            f0 = mult * fr
            slots.append(np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0])
        S = max(len(s) for s in slots)
        self.S_or, self.nh_or = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather_or = nn.Linear(F, len(slots) * S, bias=False)
        H = np.array([[w for _, w in tpl]])
        self.harm_or = nn.Linear(len(slots), 1, bias=False)
        with torch.no_grad():
            self.gather_or.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.harm_or.weight.copy_(torch.tensor(H, dtype=torch.float32))
            # OR logit = score (z units) with zero bias: wins when score > TAU=3 (same threshold as IR/B).
            # v1's constant -10 bias is removed.
            self.head.weight[3, :] = 0.0
            self.head.bias[3] = 0.0
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values
        out = self.head(sc)
        go = nn.functional.max_pool1d(self.gather_or(zs).view(B * K, 1, -1), self.S_or).view(B, K, self.nh_or)
        sor = self.harm_or(go).max(dim=1).values          # best band, (B,1)
        return torch.cat([out[:, :3], out[:, 3:] + sor], 1)
