"""iter1: v1 (HandNet) + resonance-concentration evidence for ball faults.

Physics: a ball defect strikes at random-ish times (the ball slips, cage jitter), so the envelope
spectrum has weak/unstable lines, but each strike still rings the structural resonance. The
signature is therefore a spectral power density strongly concentrated in a few kHz, while healthy
broadband noise is spread smoothly (max/min density across 1-10 kHz of only a few x).
Race faults are kept as in v1; strong periodic race lines veto the ball bonus.
"""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as T
from t2w_base import HandNet, BANDS, TAU, fault_orders  # fault frequencies come from fault_orders() inside HandNet

RES_HI = 10000.0   # bands entirely below 10 kHz: where structural resonances of a bearing housing live
C0 = 1.0           # decades (10x power) of max/min density across bands; healthy smooth noise is < ~0.5
                   # decades (seen ~0.3 in healthy windows), ringing resonance is >> 1 decade
SLOPE = TAU        # +TAU logit units per decade beyond C0 (so 1 decade beyond C0 equals the detection threshold)
VETO = 2.0         # if a race score exceeds TAU by d, ball bonus is reduced by VETO*d (periodic race lines
                   # explain the ringing better than a ball fault)


class Net(HandNet):
    def __init__(self, rpm):
        super().__init__(rpm)
        K = len(BANDS)
        sel = [k for k, (lo, hi) in enumerate(BANDS) if hi <= RES_HI]
        self.sel = sel
        # density = (mean |band signal|)^2 / bandwidth  (mean|y| ~ amplitude, squared ~ power)
        self.register_buffer("invbw", torch.tensor([1.0 / (BANDS[k][1] - BANDS[k][0]) for k in sel]))
        self.register_buffer("sel_idx", torch.tensor(sel))

    def forward(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                          # (B,K,L) rectified band signals
        amp = e.mean(dim=2)[:, self.sel_idx]                  # mean |band signal|
        dens = amp ** 2 * self.invbw + 1e-12
        conc = torch.log10(dens.max(dim=1).values / dens.min(dim=1).values)   # decades
        # --- v1 envelope pipeline (unchanged) ---
        z = torch.relu(self.fourier(e))
        B, Kk, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * Kk, 1, -1), T.NPH, T.NPH).view(B, Kk, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * Kk, 1, -1)).view(B, Kk, self.nh)
        sc = self.harm(g).max(dim=1).values                   # (B,3) IR,B,OR
        out = self.head(sc)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        bonus = SLOPE * torch.relu(conc - C0) - VETO * torch.relu(race - TAU)
        bonus = torch.relu(bonus)
        add = torch.zeros_like(out); add[:, 2] = bonus
        return out + add
