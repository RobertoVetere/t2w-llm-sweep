"""iter1: v1 (`t2w_base.HandNet`) plus a physically derived outer-race (OR) detector.

What changed vs v1 (full reasoning in REASONING_iter1.md):
  * an OR template is added: envelope lines at BPFO and 2*BPFO; every order is
    taken from t2w_base.fault_orders(), nothing is hard-coded;
  * the OR score is the MAX over those two harmonic slots (per band) and then
    the max over bands: one clearly visible BPFO harmonic is already diagnostic,
    because a small outer-race defect shows a strong fundamental while its
    harmonics decay (the observed fault had 2*BPFO at only z=1.46 < TAU);
  * the IR and B detectors and every other layer are byte-identical to v1
    (same templates, same weights, same threshold TAU), so v1's behaviour on
    those classes is preserved;
  * nothing is fitted to data: every weight and threshold below comes from a
    formula or a physical argument written next to it.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)

CLASSES = ["Normal", "IR", "B", "OR"]
F = len(FGRID)


class Net(nn.Module):
    """Hand-written bearing diagnostic network (v1 + outer-race detector).

    forward: x (B, 1, 24000) -> logits (B, 4) in the order Normal, IR, B, OR.
    Decision rule (as in v1): argmax of the logits; the Normal logit is the
    constant threshold TAU, fault logits are raw per-band z-scores.
    """

    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                     # shaft rotation frequency, Hz
        o = fault_orders()                  # all bearing orders (geometry-dependent)

        # ------------------------------------------------------------------
        # Fault templates: (order multiple of shaft, harmonic weight).
        # The IR and B rows replicate t2w_base.templates() exactly (i.e. v1),
        # so v1's behaviour on those classes is preserved by construction.
        # Weights = relative diagnostic strength of each harmonic
        # (fundamental / strong harmonics 1.0, sidebands 0.5), as in v1.
        # OR (new, this iteration): every ball hits an outer-race defect once
        # per revolution, so the demodulated envelope must contain a line at
        # BPFO; harmonics of the impulse train appear at 2*BPFO. We keep the
        # two lowest BPFO harmonics only:
        #   - they are well separated from every IR/B slot (checked below in
        #     freq space: BPFO=3.585x, 2*BPFO=7.170x shaft);
        #   - the FTF upper sideband BPFO+FTF (~3.98x shaft) is deliberately
        #     NOT used: the 5 healthy windows of this machine already carry a
        #     strong shaft-synchronous tone right at ~3.98x (z up to 5.3),
        #     so a sideband slot there would false-alarm on a healthy machine.
        tpl = {
            "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0),
                   (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
            "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
            "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
        }
        self.K = K

        # 1) filter bank: channel 2k = +h_k, channel 2k+1 = -h_k (v1, unchanged).
        #    255-tap Hamming-windowed sinc FIR, energy-normalised (v1).
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]      # torch conv1d = correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h

        # 2) pair sum |y| (rectified envelope per band) (v1, unchanged).
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0

        # 3) low-pass + decimation: envelope sampled at 48000/32 = 1500 Hz
        #    (v1, unchanged; 1500 Hz >> highest envelope line of interest).
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L

        # 4) DFT of the Hann-windowed envelope in NPH phases -> ReLU -> max =
        #    amplitude per (band, frequency) (v1, unchanged).
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        # parameter-free z-score per band: makes the TAU threshold comparable
        # across machines regardless of overall level (v1, unchanged).
        self.norm = nn.LayerNorm(F, elementwise_affine=False)

        # 5) slot selection: for every (class, harmonic) a slot of bins within
        #    +/- (1% of f0 + 1 Hz) of f0 = mult*fr.  The 1% covers rpm and
        #    geometry tolerance (v1 rule); the 1 Hz floor covers the ~2 Hz
        #    width of one Hann-windowed envelope bin.  One-hot gather.
        slots, hw = [], []
        for c in ("IR", "B", "OR"):
            hwc = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hwc.append(wt)
            hw.append(np.array(hwc) / np.sum(hwc))
        S = max(1, max(len(s) for s in slots))
        nh = len(slots)
        self.S, self.nh = S, nh
        G = np.zeros((nh * S, F))
        for s, idx in enumerate(slots):
            if len(idx):                      # empty slot = frequency above the
                for q in range(S):            # 600 Hz envelope grid (only at
                    G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
                # very high rpm): the slot stays 0 = "no evidence", which can
                # never exceed TAU, so no false alarm (v1 would crash here).
        self.gather = nn.Linear(F, nh * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)     # max over the bins of a slot (v1)

        # 6) harmonic aggregation.
        #    IR, B: v1 weighted mean of the slot values (weights above),
        #    unchanged.  OR: MAX over its harmonic slots (this iteration's new
        #    rule): the harmonic amplitudes of an outer-race fault decay with
        #    fault size, so we require "at least one BPFO harmonic clearly
        #    above noise" instead of the mean.  z is already noise-normalised
        #    per band, so a line >= TAU local std is a genuine tonal line.
        H = np.zeros((2, nh))
        s = 0
        for c in range(2):                    # rows: IR, B
            H[c, s:s + len(hw[c])] = hw[c]
            s += len(hw[c])
        self.or0 = s                          # first OR slot (OR = max of the rest)
        self.harm = nn.Linear(nh, 2, bias=False)

        # 7) logits: Normal = constant TAU; each fault logit = its score.
        #    (v1 had the OR row zeroed with bias -10 = "detector removed".)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3))
        bh = np.zeros(4)
        bh[0] = TAU                           # TAU = 3.0: a 3-sigma tonal-line
        #                                       threshold (v1 a-priori value);
        #                                       healthy machines measured <= 0.6
        #                                       inside any fault slot, so the
        #                                       margin is ~2.4 z-units.
        for c in range(3):                    # identity: logit = z-score (v1)
            Wh[c + 1, c] = 1.0
        # (bh[3] = 0.0: the OR score is passed through unchanged.)

        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)           # hand-written weights: frozen, as v1

    def forward(self, x, return_scores=False):            # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                  # (B, K, L)
        z = torch.relu(self.fourier(e))               # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                             # per-band z-score (B, K, F)
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)       # (B, K, nh)
        irb = self.harm(g)                            # (B, K, 2): IR, B (v1 rule)
        ors = g[..., self.or0:].max(dim=-1).values    # (B, K): OR = max(BPFO, 2BPFO)
        sc = torch.cat([irb, ors.unsqueeze(-1)], dim=-1)
        sc = sc.max(dim=1).values                     # best band, (B, 3) (v1 rule)
        out = self.head(sc)
        return (out, sc) if return_scores else out
