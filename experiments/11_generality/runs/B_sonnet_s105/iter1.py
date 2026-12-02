"""iter1: v1 (HandNet) unchanged for Normal/IR/OR and for the ball-roller (BSF) route,
plus a second, independent ball-fault route: the cage (FTF) route."""
import numpy as np, torch, torch.nn as nn
from t2w_base import HandNet, fault_orders, FGRID

# Physical argument: a ball defect travels with the cage, so its impacts are amplitude-modulated
# at the cage frequency FTF (and strike the load zone once per cage turn). The envelope spectrum
# of a ball fault therefore shows lines at FTF, 2FTF, 3FTF even when BSF lines are smeared by
# ball slip (observed here: BSF line shifted ~4% off nominal, outside v1's 1% tolerance).
# Healthy machines have no mechanism at FTF (z ~ 0 there), so false-alarm risk is low.
# Weights: fundamental and 3rd harmonic 1.0; 2nd harmonic 0.5 (chosen by inspection: the 2nd was
# the weakest line in the one ball window; it is also the one closest to shaft-related lines).
CAGE_HARMONICS = [(1, 1.0), (2, 0.5), (3, 1.0)]


class Net(HandNet):
    def __init__(self, rpm):
        super().__init__(rpm)
        fr = rpm / 60.0
        ftf = fault_orders()["ftf"]               # from the geometry, never hard-coded
        slots = []
        for h, _ in CAGE_HARMONICS:
            f0 = h * ftf * fr
            tol = 0.01 * f0 + 1.0                 # same tolerance rule as v1 (1% + 1 Hz bin)
            slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
        S = max(len(s) for s in slots)
        G = np.zeros((len(slots) * S, len(FGRID)))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        w = np.array([wt for _, wt in CAGE_HARMONICS]); w = w / w.sum()   # weighted mean, as v1
        self.S2 = S
        self.gather2 = nn.Linear(len(FGRID), len(slots) * S, bias=False)
        self.harm2 = nn.Linear(len(slots), 1, bias=False)
        with torch.no_grad():
            self.gather2.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.harm2.weight.copy_(torch.tensor(w[None], dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), 8, 8).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values                    # (B,3): IR,B,OR as in v1
        g2 = self.gather2(zs).view(B * K, 1, -1)
        g2 = nn.functional.max_pool1d(g2, self.S2, self.S2).view(B, K, -1)
        cage = self.harm2(g2).max(dim=1).values                # (B,1): best band
        # ball evidence = strongest of the two independent routes (BSF route, cage route)
        sb = torch.maximum(sc[:, 1:2], cage)
        sc = torch.cat([sc[:, 0:1], sb, sc[:, 2:3]], 1)
        return self.head(sc)
