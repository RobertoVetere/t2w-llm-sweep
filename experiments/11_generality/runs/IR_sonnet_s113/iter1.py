"""iter1: v1 + inner-race (IR) detector. Everything else (B, OR, Normal threshold) is identical to v1.

IR physics: a spall on the inner race is hit by every ball, giving impacts at BPFI (inner race rotates with the
shaft, so the impacts are also amplitude-modulated at 1x shaft). It excites resonances, hence an envelope-spectrum
line at BPFI (and a weaker one at 2xBPFI). Same recipe as for OR/B: z-scored envelope spectrum, weighted mean of
harmonic bins, max over bands, logit = score vs Normal constant TAU=3 (a z of ~3 is the a-priori alarm level).
"""
import numpy as np, torch, torch.nn as nn
import t2w_base as tb
from t2w_base import *   # constants, bandpass, fault_orders


def templates_v2():
    o = tb.fault_orders()
    t = dict(tb.templates())
    # IR: fundamental BPFI weight 1 (the line that carries the energy of a single-point inner-race defect),
    # 2xBPFI weight 0.5 (second harmonic is weaker/more band-limited, as for the B template's fundamental).
    # Sits at 5.4x shaft: far (>1 Hz+1% tolerance) from BPFO, 2xBSF, 3x etc., so no overlap with B/OR bins.
    t["IR"] = [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5)]
    return t


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS); fr = rpm / 60.0; self.K = K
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
        L = (WIN - TAPS + 1) // POOL; self.L = L
        tt = np.arange(L) / FENV; hann = np.hanning(L); F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        tpl = templates_v2()
        slots, harm_w, order = [], [], ['IR', 'B', 'OR']
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                slots.append(np.where(np.abs(FGRID - f0) <= tol)[0]); hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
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
        bh[0] = TAU                       # Normal = a-priori threshold, as in v1
        for c in range(3):
            Wh[c + 1, c] = 1.0            # IR, B, OR logits = their scores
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
