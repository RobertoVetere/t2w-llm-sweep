"""iter1 = v1 (t2w_base.HandNet) + a real outer-race (OR) detector.

Everything is as in v1 except for the OR branch.  Changes (see REASONING_iter1.md):

 1. NEW OR template, all orders from t2w_base.fault_orders():
      (BPFO, 1.0)                 impact repetition rate: every ball strikes a
                                  stationary outer-race defect once per shaft
                                  revolution, so the impact rate is BPFO * f_shaft
      (2*BPFO, 1.0)               2nd harmonic of the impact rate
      (BPFO-1, 0.5), (BPFO+1, 0.5) +-1x shaft sidebands: the impact amplitude is
                                  modulated once per revolution by the rotating
                                  load zone
    3*BPFO is deliberately NOT used: for the 6205 geometry 3*BPFO = 10.755x
    lies within 0.08x of 2*BPFI = 10.830x (an IR harmonic), inside the slot
    tolerance, which would let an IR fault cross-talk into the OR detector.

 2. OR score = MAX over its slots and bands ("presence" test): an OR fault is
    declared when ANY characteristic OR frequency stands out in the envelope.
    A mean over harmonics (v1's IR/B rule) would fail, because a small OR
    fault shows only the fundamental (here z=3.34 at BPFO but 0.36 at 2*BPFO).

 3. OR logit = that presence score (v1: constant -10, so it could never win).
    Normal logit stays the a-priori threshold TAU = 3.0 (3 sigma of the
    z-scored envelope, inherited from t2w_base), and the IR and B scores use
    the exact same slots and normalized weights as v1, so v1's behaviour on
    Normal / IR / B is preserved.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      fault_orders, templates, bandpass)


def or_template():
    """(shaft-order multiple, weight) pairs of the outer-race detector.
    Every order comes from t2w_base.fault_orders() so the geometry can change."""
    o = fault_orders()
    return [(o["bpfo"], 1.0),          # impact repetition rate (stationary fault)
            (2 * o["bpfo"], 1.0),      # 2nd harmonic of the impact rate
            (o["bpfo"] - 1.0, 0.5),    # -1x shaft sideband (load-zone modulation)
            (o["bpfo"] + 1.0, 0.5)]    # +1x shaft sideband


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, pairs +h/-h (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]              # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y|, the rectified envelope (identical to v1)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at FENV Hz (identical to v1)
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projection on NPH phases, Hann windowed, DC-free (v1)
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                v = v - v.mean() * hann / hann.mean()   # remove the DC term
                P[i * NPH + j] = v
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) one-hot bin slots around each characteristic frequency
        #    slot tolerance: +-1% of f0 + 1 Hz (speed/estimation slack, as v1)
        tpl = dict(templates())            # IR and B templates of v1
        tpl["OR"] = or_template()          # NEW: outer-race template
        order = ["IR", "B", "OR"]
        slots, hw_by_class = [], {}
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:
                    # at very high rpm the characteristic frequency can lie above
                    # the 600 Hz envelope grid: clamp to the nearest observable bin
                    idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])
                slots.append(idx)
                hw.append(wt)
            hw_by_class[c] = np.array(hw)
        S = max(len(s) for s in slots)
        nIR, nB, nOR = (len(tpl[c]) for c in order)
        nh = len(slots)
        self.nh, self.S = nh, S
        self.nOR, self.OR0 = nOR, nIR + nB        # OR slots are the last nOR
        G = np.zeros((nh * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, nh * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) per-class harmonic scores
        #    IR, B: normalized weighted sum, EXACTLY v1's rule (weights
        #           (1,1,0.5,0.5) for IR, (1,1,0.5) for B, normalized to sum 1)
        #    OR:    presence score = max over its slots, computed in forward()
        H = np.zeros((2, nh))
        s = 0
        for row, c in enumerate(order[:2]):
            hw = hw_by_class[c]
            H[row, s:s + len(hw)] = hw / hw.sum()
            s += len(hw)
        self.harm = nn.Linear(nh, 2, bias=False)
        self.or_max = nn.MaxPool1d(nOR, nOR)      # max over the OR harmonics
        # 7) head: Normal logit = TAU = 3.0, the a-priori 3-sigma threshold
        #    (inherited from t2w_base, unchanged); each fault logit is its
        #    class score, so a fault wins iff a characteristic frequency
        #    exceeds 3 sigma of the z-scored envelope spectrum.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                               # TAU = 3.0 from t2w_base
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                        # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 2): [IR, B] as v1
        om = g[:, :, self.OR0:self.OR0 + self.nOR]      # (B, K, nOR) OR slots
        om = self.or_max(om.reshape(B * K, 1, self.nOR)).view(B, K, 1)
        sc = torch.cat([sc, om], dim=2)                 # (B, K, 3): [IR, B, OR]
        sc = sc.max(dim=1).values                       # best band per class
        return self.head(sc)                            # (B, 4) logits


if __name__ == "__main__":
    # smoke test on synthetic white noise (no case data): all logits must be
    # Normal > IR,B,OR
    rng = np.random.default_rng(0)
    for rpm in (1500, 1750, 2000):
        net = Net(rpm).eval()
        x = torch.tensor(rng.normal(size=(2, 1, WIN)), dtype=torch.float32) * 0.01
        with torch.no_grad():
            lg = net(x)
        print(rpm, lg.numpy().round(3), "pred:", int(lg[0].argmax()))
