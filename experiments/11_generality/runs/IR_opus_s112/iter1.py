"""iter1: v1 (t2w_base.HandNet) + an inner-race (IR) detector written from bearing physics.

Unchanged from v1: filter bank (5 bands), rectification, envelope at 1500 Hz, envelope spectrum
by 8-phase Fourier projections, z-score per band (parameter-free LayerNorm), bin gathering with
tolerance 1 % + 1 Hz, B and OR templates and weights, MaxPool over bands, Normal logit = TAU.

New (IR):
  An inner-race spall is fixed to the rotating ring. Every roller hits it -> impacts at BPFI.
  Because the spall travels through the load zone once per revolution, the impact train is
  amplitude-modulated at the shaft rate fr: the envelope spectrum shows BPFI, its harmonics, the
  sidebands BPFI +/- fr and a line at 1x shaft. Outer-race spalls are stationary (no shaft
  modulation); ball spalls are modulated at the cage rate FTF, not at fr. So shaft-rate modulation
  is IR-specific evidence among the three fault classes, but 1x alone can also come from
  unbalance/looseness, therefore it is only counted up to the level of the BPFI carrier itself:
      mod     = max(z(1x), z(BPFI - fr), z(BPFI + fr))          # any form of shaft modulation
      IR      = [1.0 * z(BPFI) + 0.5 * z(2 BPFI) + 0.5 * min(mod, z(BPFI))] / 2.0
  min(a, b) = b - relu(b - a) is written with a Linear + ReLU + Linear.
  Weights: the fundamental gets 1.0; 2xBPFI gets 0.5 because for an IR fault the impacts travel
  through the rotating ring, the rolling elements and the outer ring (longer, time-varying
  transmission path), so energy leaks into sidebands and harmonics are weaker than for OR (where
  v1 weights 1x and 2x BPFO equally). Modulation gets 0.5 (supporting evidence, never alone:
  gated by the carrier). Division by the total weight 2.0 keeps the score a z-score, so the same
  a-priori threshold TAU = 3 (Normal logit) applies as for B and OR.
  Consequence: with z(BPFI) = 0 the IR score is at most 0.25 * z(2BPFI) -> no IR alarm without a
  BPFI line; with no shaft modulation and no harmonic, BPFI needs z >= 2*TAU = 6 to alarm.
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, templates, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU, CLASSES)


def ir_template():
    """IR slots as multiples of shaft speed (all from fault_orders()).
    Returns list of (name, order). The order of the slots is used by the network."""
    o = fault_orders()
    bpfi = o["bpfi"]
    return [("bpfi", bpfi), ("2bpfi", 2 * bpfi),
            ("1x", 1.0),                       # shaft rate itself (a kinematic order, not a fault freq.)
            ("bpfi-1x", bpfi - 1.0), ("bpfi+1x", bpfi + 1.0)]


W_BPFI, W_2BPFI, W_MOD = 1.0, 0.5, 0.5        # see module docstring for the physical argument
W_TOT = W_BPFI + W_2BPFI + W_MOD              # normalisation -> score stays on the z scale


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y|
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections (Hann, DC removed), 8 phases -> modulus by max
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

        # 5) bin gathering. Slot list: B (3), OR (2) exactly as v1, then IR (5).
        tpl = templates()
        slots = []
        slot_of = {}
        for c in ["B", "OR"]:
            for q, (mult, wt) in enumerate(tpl[c]):
                slot_of[(c, q)] = len(slots)
                slots.append(mult * fr)
        for name, mult in ir_template():
            slot_of[("IR", name)] = len(slots)
            slots.append(mult * fr)
        idxs = []
        for f0 in slots:
            tol = 0.01 * f0 + 1.0            # same tolerance as v1: 1 % speed/geometry error + 1 bin
            idxs.append(np.where(np.abs(FGRID - f0) <= tol)[0])
        S = max(len(s) for s in idxs)
        self.S, self.nh = S, len(idxs)
        G = np.zeros((len(idxs) * S, F))
        for s, idx in enumerate(idxs):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(idxs) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)

        # 6) shaft-modulation evidence: max over the 3 contiguous slots (1x, BPFI-fr, BPFI+fr)
        self.mod_lo = slot_of[("IR", "1x")]
        assert slot_of[("IR", "bpfi+1x")] == self.mod_lo + 2
        self.modmax = nn.MaxPool1d(3, 3)
        # gap = relu(z(BPFI) - mod)  ->  min(mod, z(BPFI)) = z(BPFI) - gap
        self.gap = nn.Linear(self.nh + 1, 1, bias=False)
        Wg = np.zeros((1, self.nh + 1))
        Wg[0, slot_of[("IR", "bpfi")]] = 1.0
        Wg[0, self.nh] = -1.0                     # last feature = mod

        # 7) class scores (Normal unused, IR, B, OR) as weighted means of z-scores
        #    features = [slots (nh), mod (1), gap (1)]
        H = np.zeros((3, self.nh + 2))
        for c, row in (("B", 1), ("OR", 2)):
            hw = np.array([wt for _, wt in tpl[c]])
            hw = hw / hw.sum()                     # v1 normalisation, unchanged
            for q in range(len(hw)):
                H[row, slot_of[(c, q)]] = hw[q]
        H[0, slot_of[("IR", "bpfi")]] = (W_BPFI + W_MOD) / W_TOT     # W_BPFI*b + W_MOD*(b - gap)
        H[0, slot_of[("IR", "2bpfi")]] = W_2BPFI / W_TOT
        H[0, self.nh + 1] = -W_MOD / W_TOT
        self.harm = nn.Linear(self.nh + 2, 3, bias=False)

        # 8) head: Normal = constant TAU (a-priori z threshold), fault logits = their score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        Wh[1, 0] = 1.0     # IR
        Wh[2, 1] = 1.0     # B
        Wh[3, 2] = 1.0     # OR
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.gap, Wg), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        mod = self.modmax(g[..., self.mod_lo:self.mod_lo + 3].reshape(B * K, 1, 3)).view(B, K, 1)
        gap = torch.relu(self.gap(torch.cat([g, mod], dim=-1)))
        sc = self.harm(torch.cat([g, mod, gap], dim=-1))  # (B, K, 3): IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
