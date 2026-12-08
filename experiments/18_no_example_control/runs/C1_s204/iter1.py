"""iter1: v1 (t2w_base.HandNet) + two physically motivated additions for ball faults.

1) Cage-modulated ball template. A ball defect is not always loaded: it orbits with the
   cage, entering and leaving the load zone once per cage revolution, so its impacts are
   amplitude-modulated at the fundamental train frequency FTF. In the envelope spectrum this
   shows up as the cage family (FTF, 2xFTF, 3xFTF) together with the ball-spin line 2xBSF
   (the defect strikes inner and outer race once each per ball revolution). v1 only looked
   at BSF / 2xBSF / 4xBSF and therefore missed modulated ball faults. The new B score is
   max(v1 B template, cage-modulated template); IR and OR templates are untouched.
2) Impulsiveness gate. A localized defect produces short impacts, which raise the kurtosis
   of the resonance-band signal above the Gaussian value 3 of healthy, broadband machine
   noise. When the signal is clearly impulsive, less spectral periodicity is needed to
   declare a fault: the Normal logit (the detection threshold TAU) is lowered, at most to
   TAU/2. Without impulsiveness v1's threshold is kept exactly, so false-alarm behaviour on
   non-impulsive healthy signals is unchanged.
All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch
import torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders

# Gaussian noise has kurtosis 3. Rule of thumb in bearing condition monitoring: kurtosis
# above ~2x the Gaussian value (6) means impacts are present. We start lowering the
# threshold at 6 and reach the full reduction at 12 (4x Gaussian, unambiguous impacts).
K_GAUSS = 3.0
K_ON = 2.0 * K_GAUSS          # 6: impulsiveness starts to count
K_FULL = 4.0 * K_GAUSS        # 12: fully impulsive
# Maximum relief of the detection threshold: still demand a coherent periodic line of
# z = TAU/2 = 1.5 (far above the ~0.3 seen for random bins of a z-scored spectrum).
RELIEF = 0.5


def cage_template():
    """(multiple of shaft speed, weight) for a ball defect modulated by the cage."""
    o = fault_orders()
    # Equal weights: FTF and its first two harmonics describe the load-zone modulation
    # (a non-sinusoidal on/off envelope has several harmonics); 2xBSF is the carrier
    # periodicity of the ball defect itself. Each line is one independent piece of evidence.
    return [(o["ftf"], 1.0), (2 * o["ftf"], 1.0), (3 * o["ftf"], 1.0), (2 * o["bsf"], 1.0)]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = tb.HandNet(rpm)
        fr = rpm / 60.0
        F = self.base.F
        tpl = cage_template()
        slots = []
        for mult, _ in tpl:
            f0 = mult * fr
            tol = 0.01 * f0 + 1.0        # same tolerance rule as v1 (1% speed slip + 1 Hz bin)
            idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
            slots.append(idx)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.cage_gather = nn.Linear(F, len(slots) * S, bias=False)
        w = np.array([wt for _, wt in tpl]); w = w / w.sum()     # weighted mean of z-scores
        self.cage_harm = nn.Linear(len(slots), 1, bias=False)
        with torch.no_grad():
            self.cage_gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.cage_harm.weight.copy_(torch.tensor(w[None], dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        b = self.base
        s = b.fb(x)                                   # (B, 2K, T): channels +h, -h
        band = s[:, 0::2]                             # band-passed signals
        # kurtosis per band: E[y^4] / E[y^2]^2 (band signals are zero-mean)
        p2 = (band ** 2).mean(-1)
        kurt = (band ** 4).mean(-1) / (p2 ** 2 + 1e-12)
        kmax = kurt.max(dim=1).values                 # most impulsive resonance band
        gate = torch.clamp((kmax - K_ON) / (K_FULL - K_ON), 0.0, 1.0)

        # v1 envelope-spectrum pipeline
        e = b.pool(b.absum(torch.relu(s)))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), tb.NPH, tb.NPH).view(B, K, b.F)
        zs = b.norm(m)
        g = b.slotmax(b.gather(zs).view(B * K, 1, -1)).view(B, K, b.nh)
        sc = b.harm(g).max(dim=1).values              # (B, 3): IR, B, OR as in v1

        gc = nn.functional.max_pool1d(self.cage_gather(zs).view(B * K, 1, -1), self.S, self.S)
        cage = self.cage_harm(gc.view(B, K, self.nh)).squeeze(-1).max(dim=1).values  # (B,)
        sc = torch.stack([sc[:, 0], torch.maximum(sc[:, 1], cage), sc[:, 2]], dim=1)

        out = b.head(sc)
        out = torch.cat([out[:, :1] - tb.TAU * RELIEF * gate[:, None], out[:, 1:]], dim=1)
        return out
