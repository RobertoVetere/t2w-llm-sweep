"""iter1: HandNet (v1) with a corrected ball-fault (B) signature.

Everything up to the z-scored envelope spectrum per band is identical to v1
(same filter bank, rectification, decimation, Fourier projections, LayerNorm).
Only the B evidence changes: v1 assumed a ball spall always strikes BOTH races
on every ball spin (energy at 2xBSF, 4xBSF, BSF given half weight). A ball spall
strikes a race only while the rolling (spin) axis places the defect on the
contact path; with one-race contact the impacts repeat once per ball spin, i.e.
at BSF itself, and because the ball is carried round by the cage, the defect
enters and leaves the load zone at the cage rate FTF, which appears as an FTF
line in the envelope. B is therefore scored as the max of two physical
hypotheses:
  B_double: v1 template (2xBSF, 4xBSF, BSF)  -> v1 behaviour kept;
  B_single: BSF line (weight 1) supported by the cage-rate line FTF (weight 0.5).
IR and OR templates, the threshold TAU and the Normal logit are unchanged.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (HandNet, fault_orders, templates, FGRID, NPH, TAU)


def b_single_template():
    """One-race ball contact: impacts at BSF, load-zone modulation at FTF.
    Weight 1.0 on BSF (the impact rate itself, primary evidence) and 0.5 on FTF
    (secondary: modulation line, also lower in frequency where the envelope
    spectrum is noisier), same 1 : 0.5 primary/secondary ratio v1 uses for
    IR sidebands and for the BSF line in its B template."""
    o = fault_orders()
    return [(o["bsf"], 1.0), (o["ftf"], 0.5)]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        base = HandNet(rpm)                      # v1 front end, weights from physics
        self.fb, self.absum, self.pool = base.fb, base.absum, base.pool
        self.fourier, self.norm = base.fourier, base.norm
        self.K, self.F = base.K, base.F
        fr = rpm / 60.0
        tpl = templates()
        # hypotheses in output order: IR, B_double, B_single, OR
        hyps = [tpl["IR"], tpl["B"], b_single_template(), tpl["OR"]]
        slots, harm_w = [], []
        for h in hyps:
            hw = []
            for mult, wt in h:
                f0 = mult * fr
                # same tolerance as v1: 1 % slip/speed uncertainty + 1 Hz bin
                tol = 0.01 * f0 + 1.0
                slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of lines
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, self.F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # one-hot bin pick
        self.gather = nn.Linear(self.F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)                      # best bin in tolerance
        H = np.zeros((len(hyps), len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), len(hyps), bias=False)
        # head: Normal = constant TAU (z-score alarm level, unchanged from v1);
        # fault logits = hypothesis score (B takes the max of its two hypotheses)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):           # x: (B, 1, 24000)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                     # envelope, (B, K, L)
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                                # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        h = self.harm(g)                                 # (B, K, 4 hypotheses)
        b = torch.maximum(h[..., 1], h[..., 2])          # either ball-contact mode
        sc = torch.stack([h[..., 0], b, h[..., 3]], dim=-1)
        sc = sc.max(dim=1).values                        # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
