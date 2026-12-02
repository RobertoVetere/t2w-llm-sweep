"""iter1: v1 (t2w_base.HandNet) + an inner-race (IR) detector built from bearing physics.

Only change w.r.t. v1: the IR logit, which was a constant -10, now comes from an IR template.
Normal (= TAU), B and OR paths are exactly those of v1 (same filters, same templates, same weights).

IR physics: a spall on the inner race rotates with the shaft. Each ball that rolls over it
gives an impact -> envelope line at BPFI. Because the spall moves in and out of the radial
load zone once per revolution, the impact amplitude is modulated at the shaft frequency fr,
so the envelope spectrum shows BPFI flanked by sidebands BPFI +/- fr. An outer-race spall is
fixed in the load zone (no fr modulation), so the sidebands are the IR signature.
Template:   carrier BPFI (weight 1.0)
            first sideband pair BPFI-fr / BPFI+fr, one slot holding the bins of BOTH, so the
            slot max-pool takes whichever side is stronger (weight 0.5: a sideband carries at
            most half of the modulated energy of the carrier for a 100 % AM index).
2xBPFI is deliberately NOT used: 2*BPFI = 10.83 x fr lies within the 1 %+1 Hz tolerance of
3*BPFO = 10.75 x fr, so it would make OR faults vote IR. BPFI +/- 2fr are not used either
(BPFI-2fr = 3.415 x fr is only ~5 Hz from BPFO and inside the Hann main lobe).
All orders come from t2w_base.fault_orders(), so geometry can be changed there.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """class -> list of (list of shaft orders sharing one slot, weight).
    B and OR are v1's templates unchanged (one order per slot)."""
    o = fault_orders()
    return {
        "IR": [([o["bpfi"]], 1.0),                              # carrier
               ([o["bpfi"] - 1.0, o["bpfi"] + 1.0], 0.5)],      # +/- 1x shaft sidebands (either side)
        "B":  [([2 * o["bsf"]], 1.0), ([4 * o["bsf"]], 1.0), ([o["bsf"]], 0.5)],
        "OR": [([o["bpfo"]], 1.0), ([2 * o["bpfo"]], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, channel 2k = +h_k, 2k+1 = -h_k (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+h)+ReLU(-h) = |y|  (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimate -> envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases (identical to v1)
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score of envelope spectrum
        # 5) bin selection. Tolerance per order = 1 % (speed/slip uncertainty) + 1 Hz (bin grid),
        #    as in v1. A slot may hold several orders (union of bins) -> slot max = best of them.
        tpl = templates()
        order = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mults, wt in tpl[c]:
                idx = []
                for mult in mults:
                    f0 = mult * fr
                    tol = 0.01 * f0 + 1.0
                    idx += list(np.where(np.abs(FGRID - f0) <= tol)[0])
                slots.append(np.array(sorted(set(idx))))
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weights normalised to 1 -> score is a z-score
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition (max unaffected)
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))     # rows: IR, B, OR
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits. Normal = constant TAU (a fault must exceed a z-score of 3, fixed a priori in v1,
        #    the same evidence threshold for every fault class). Fault logit = its template score.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band, (B, 3) = IR, B, OR
        out = self.head(sc)
        return (out, sc) if return_scores else out
