"""iter1: v1 (HandNet, untouched for Normal/B/OR) + a physics-based inner-race (IR) detector.

Observation (see REASONING_iter1.md): v1's z-score (LayerNorm) is useless at high bands because envelope
amplitudes there are tiny and LayerNorm's eps (1e-5) swamps the variance; in the IR window the BPFI line is
7-15x the median of the envelope spectrum in EVERY band, while in healthy windows it is <=2.6x.
So the IR branch uses a scale-free statistic: peak / median of the envelope spectrum (no eps problem).
"""
import numpy as np
import torch, torch.nn as nn
import t2w_base as T
from t2w_base import HandNet, fault_orders, FGRID, NPH, TAU

# IR template: (multiple of BPFI, weight). A localised inner-race defect rotates with the shaft, so the
# strongest line is BPFI itself; its 2nd harmonic is weaker (impacts are short, spectrum decays) -> weight 0.5.
IR_TEMPLATE = [(1.0, 1.0), (2.0, 0.5)]
# Healthy noise: the max of ~3 neighbouring bins of a noise spectrum relative to its median is ~2-3
# (seen <=2.6 over 5 bands); a real line must clearly exceed that. Threshold set at ~2x noise level.
R0 = 5.0
# logit slope: IR logit = TAU + GAIN*(ratio - R0): ratio=R0 ties Normal's constant logit TAU; each extra
# unit of peak/median adds 0.5 logit. Fixed a priori.
GAIN = 0.5
TOL_REL, TOL_ABS = 0.01, 1.0     # same bin tolerance as v1 (slip / rpm uncertainty)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)                 # v1: handles Normal, B, OR exactly as before
        b = self.base
        fr = rpm / 60.0
        o = fault_orders()
        slots = []
        for mult, wt in IR_TEMPLATE:
            f0 = mult * o["bpfi"] * fr
            tol = TOL_REL * f0 + TOL_ABS
            slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, b.F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.ir_gather = nn.Linear(b.F, len(slots) * S, bias=False)
        w = np.array([wt for _, wt in IR_TEMPLATE])
        self.ir_harm = nn.Linear(len(slots), 1, bias=False)   # weighted mean of harmonics ratios
        with torch.no_grad():
            self.ir_gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.ir_harm.weight.copy_(torch.tensor((w / w.sum())[None], dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                                  # (B,1,24000) -> (B,4)
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).reshape(B, K, b.F)
        # --- v1 path (identical to HandNet.forward) ---
        zs = b.norm(m)
        g = b.slotmax(b.gather(zs).reshape(B * K, 1, -1)).reshape(B, K, b.nh)
        out = b.head(b.harm(g).max(dim=1).values)
        # --- IR branch: peak / median of the raw envelope spectrum, per band ---
        gi = self.ir_gather(m).reshape(B * K, 1, -1)
        gi = nn.functional.max_pool1d(gi, self.S, self.S).reshape(B, K, self.nh)
        med = m.median(dim=-1).values.unsqueeze(-1).clamp_min(1e-12)
        ratio = self.ir_harm(gi / med).squeeze(-1)         # (B,K)
        score = ratio.max(dim=1).values                    # best band
        ir = TAU + GAIN * (score - R0)
        return torch.cat([out[:, :1], ir[:, None], out[:, 2:]], dim=1)
