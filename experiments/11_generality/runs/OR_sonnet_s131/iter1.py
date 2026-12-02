"""iter1: v1 + outer-race (OR) detector. Same pipeline; one extra template class."""
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders, FGRID, NPH, BANDS, TAPS, POOL, FENV, WIN, TAU, bandpass


def templates():
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],   # unchanged from v1
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],                              # unchanged from v1
        # OR: the outer race is fixed w.r.t. the load, so impacts are strictly periodic at BPFO with NO
        # shaft-rate sidebands (unlike IR) -> only the carrier harmonics BPFO and 2*BPFO, equal weight.
        # (3*BPFO = 10.75x lies near no other template line; 2 harmonics suffice to resist a lone noise peak.)
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS); fr = rpm / 60.0
        self.K = K
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h; w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        tpl = templates()
        classes = ['IR', 'B', 'OR']
        slots, harm_w = [], []
        for c in classes:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx); hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weights sum to 1 -> score is a weighted mean z
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots))); s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw; s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                    # Normal wins unless a fault score (mean z) exceeds TAU=3 (same as v1)
        for c in range(3):
            Wh[c + 1, c] = 1.0         # OR logit now = OR score, same scale/threshold as IR and B
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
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
        return self.head(sc)
