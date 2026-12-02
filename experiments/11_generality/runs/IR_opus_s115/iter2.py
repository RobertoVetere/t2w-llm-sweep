"""iter2: iter1 (v1 + physics IR detector) with two IR-only refinements (see REASONING_iter2.md):
  (a) IR evidence combined as a matched filter: weights normalised by their L2 norm instead of
      their sum, so the combined score keeps unit variance under noise and TAU keeps its meaning;
  (b) explain-away of ball-fault cage sidebands: the part of the IR evidence that a ball fault
      could produce through cage sidebands of 2xBSF (2BSF+2FTF ~ BPFI, 2BSF-FTF ~ BPFI-fr) is
      subtracted, bounded by the AM limit (a sideband <= 0.5 x its carrier).

From iter1: the IR logit, which in v1 was a constant -10, comes from an IR template.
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
        # (a) IR combination = matched filter. Under the no-fault hypothesis every z-scored bin
        #     has unit variance and the carrier/sideband bins are independent (they are >= fr apart,
        #     far beyond the ~4 Hz Hann main lobe), so sum_i w_i z_i has std ||w||_2. Dividing by
        #     ||w||_2 (not by sum w, as v1 does) gives a statistic with the SAME null distribution
        #     as a single z, so it is compared with the same TAU while summing the evidence of
        #     carrier and sideband (gain sum(w)/||w||_2 = 1.5/sqrt(1.25) = 1.34 for an AM line pair).
        #     Applied to IR only: B and OR rows must stay exactly those of v1.
        w_ir = np.array([wt for _, wt in tpl["IR"]])
        H[0, :len(w_ir)] = w_ir / np.sqrt((w_ir ** 2).sum())
        # (b) explain-away. A ball spall hits both races once per ball spin -> 2xBSF, amplitude
        #     modulated at the cage rate FTF as the ball travels through the load zone. Its
        #     cage sidebands 2BSF+2FTF (5.51 x fr for the 6205) and 2BSF-FTF (4.32 x fr) fall
        #     within ~3 Hz of BPFI (5.415) and BPFI-fr (4.415), i.e. inside the IR slots' Hann
        #     main lobe. For amplitude modulation a sideband is at most 0.5 x its carrier
        #     (100 % modulation index), so at most KAPPA = 0.5 * z(2xBSF) of each IR line can be
        #     cage-sideband leakage of a ball fault; that bound is subtracted from the IR score
        #     (through ReLU: only positive 2xBSF evidence can explain anything away).
        #     An inner-race fault itself puts nothing at 2xBSF (its lines are BPFI +/- k fr and
        #     k fr; nearest, 5 fr and BPFI-fr, are > 8 Hz from 2xBSF at these speeds).
        #     Geometry guard: if the 2xBSF slot shares bins with an IR slot, the IR line itself
        #     would be "explained away", so the term is disabled for that geometry/speed.
        KAPPA = 0.5
        i2bsf = len(tpl["IR"])                         # first B slot = 2xBSF (v1 template order)
        ir_bins = set(np.concatenate(slots[:len(tpl["IR"])]).tolist())
        overlap = len(ir_bins & set(slots[i2bsf].tolist())) > 0
        Ex = np.zeros((1, len(slots)))
        if not overlap:
            # same scale as the IR row: each IR line loses KAPPA*z(2BSF) of its weighted evidence
            Ex[0, i2bsf] = -KAPPA * w_ir.sum() / np.sqrt((w_ir ** 2).sum())
        self.explain = nn.Linear(len(slots), 1, bias=False)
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
                         (self.harm, H), (self.explain, Ex), (self.head, Wh)]:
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
        sc = self.harm(g)                               # (B, K, 3) = IR, B, OR per band
        ir = sc[..., :1] + self.explain(torch.relu(g))  # IR minus cage-sideband leakage bound
        sc = torch.cat([ir, sc[..., 1:]], dim=-1)
        sc = sc.max(dim=1).values                       # best band (MaxPool over K)
        out = self.head(sc)
        return (out, sc) if return_scores else out
