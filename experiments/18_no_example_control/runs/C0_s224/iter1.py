"""iter1: HandNet v1 + a ball-fault path that does not require a full harmonic comb.

All fault frequencies come from t2w_base.fault_orders(); every weight is a formula or a
physical choice stated next to it. Nothing is fitted to data.
"""
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, FGRID, NPH, TAU, fault_orders

# Ball-line tolerance. The races are fixed to the rings, so BPFO/BPFI follow the shaft with
# only ~1-2 % slip (v1 uses 1 % + 1 Hz). The ball spin rate BSF also depends on the actual
# contact angle and on ball skidding, which change with load and wander inside the window;
# observed ball-spin lines are commonly 2-3 % off their nominal value. So the ball lines get
# twice the relative tolerance of v1 (2 %) plus the same 1 Hz for the 1 Hz grid resolution.
B_REL_TOL = 0.02
B_ABS_TOL = 1.0

# Single-line weights for the ball path. A spalled ball strikes the inner and the outer race
# once each per spin revolution, so 2xBSF is the main line (weight 1: one line at z >= TAU
# is enough, the same evidence level v1 asks of a whole comb). 1xBSF only appears through the
# asymmetry between the two contacts and 4xBSF is a higher harmonic that the envelope low-pass
# and the impact width attenuate; a lone such line is weaker evidence, so it must reach
# TAU / 0.75 = 4 sigma before it alone can call B (weight 0.75).
W_2BSF = 1.0
W_WEAK = 0.75


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)                 # v1, unchanged: IR and OR paths are preserved
        fr = rpm / 60.0
        o = fault_orders()
        # Ball lines. Why a separate "any single line" path: the defect on a ball is not always
        # in the rolling track (the spin axis of the ball wanders), so impacts come in bursts
        # and the envelope spectrum often shows one dominant line instead of the regular comb
        # that a race defect gives. v1 averages BSF/2BSF/4BSF (weights 0.5/1/1 normalised by
        # 2.5), so one line at z=5 gives only 2 < TAU and the fault is missed.
        # Lines deliberately NOT used, because they coincide with IR/OR lines within
        # ~0.1 shaft orders and would steal race faults: 3xBSF (~2xBPFO),
        # 2xBSF-FTF (~BPFI-1), 2xBSF+FTF (close to BPFI for this geometry).
        lines = [(2 * o["bsf"], W_2BSF), (o["bsf"], W_WEAK), (4 * o["bsf"], W_WEAK)]
        F = len(FGRID)
        slots = []
        for mult, _ in lines:
            f0 = mult * fr
            tol = B_REL_TOL * f0 + B_ABS_TOL
            idx = np.where(np.abs(FGRID - f0) <= tol)[0]
            slots.append(idx)
        S = max(len(s) for s in slots)
        G = np.zeros((len(lines) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating a valid bin
        self.S, self.nl = S, len(lines)
        self.bgather = nn.Linear(F, len(lines) * S, bias=False)
        self.bmax = nn.MaxPool1d(S, S)
        # Per-line weight as a 1x1 conv (diagonal scaling of each line's peak z).
        self.bw = nn.Conv1d(len(lines), len(lines), 1, bias=False, groups=len(lines))
        with torch.no_grad():
            self.bgather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.bw.weight.copy_(torch.tensor([w for _, w in lines], dtype=torch.float32).view(-1, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        b = self.base
        # Envelope spectrum z-scores per band, exactly as v1.
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        Bn, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(Bn * K, 1, -1), NPH, NPH).view(Bn, K, b.F)
        zs = b.norm(m)
        # v1 class scores (IR, B, OR) per band.
        g = b.slotmax(b.gather(zs).view(Bn * K, 1, -1)).view(Bn, K, b.nh)
        sc = b.harm(g)                                       # (B, K, 3)
        # Ball single-line evidence per band: max over lines of weight * peak z.
        gb = self.bmax(self.bgather(zs).view(Bn * K, 1, -1)).view(Bn * K, self.nl, 1)
        sb = self.bw(gb).view(Bn, K, self.nl).max(dim=2).values   # (B, K)
        # B score = max(v1 comb average, single-line evidence): the comb path is kept, so
        # any window that v1 called B is still called B.
        sB = torch.maximum(sc[..., 1], sb)
        sc = torch.stack([sc[..., 0], sB, sc[..., 2]], dim=-1)
        sc = sc.max(dim=1).values                            # best band, as v1
        return b.head(sc)                                    # Normal logit = TAU, as v1
