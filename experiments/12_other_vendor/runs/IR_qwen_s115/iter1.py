"""iter1: v1 envelope network with the inner-race (IR) detector restored.

Changes vs v1 (HandNet in t2w_base.py):
  1. IR template restored: comb lines BPFI, 2*BPFI and BPFI - 1*shaft, all
     built from t2w_base.fault_orders() multiplied by the shaft frequency
     (bearing geometry is never hard-coded here).
  2. IR scoring uses a 2-passband corroboration rule: the score of an IR line
     is the 2nd-highest z across the 5 passbands, then max over the 3 lines.
     Physical argument: a bearing impact excites a WIDEBAND structural
     resonance, so a genuine fault line must appear in at least two
     passbands; a lone single-band spike at a fault frequency is a
     band-specific tone/noise and is ignored.
  3. The B and OR detectors are kept bit-for-bit identical to v1 (weighted
     harmonic sum, max over passbands), and the a-priori threshold
     TAU = 3.0 (the Normal logit) is unchanged from v1.

All weights come from formulas or physical arguments (comment next to each).
No data is read or fitted at construction time.
"""
import math
import numpy as np
import torch, torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, CLASSES,
                      fault_orders, bandpass)

TAU = 3.0   # a-priori threshold, v1's value, kept unchanged: a fault line
            # must stand 3 std devs above the mean of its passband's
            # envelope spectrum (3-sigma outlier rule, p ~ 1.3e-3 per bin).
            # With the 2-passband corroboration below, a false alarm needs
            # two (nearly) independent bands to exceed together,
            # ~ (1.3e-3)^2 per line, i.e. expected false alarms per window
            # << 1 even with several lines tested.

K = len(BANDS)   # number of passbands (= 5 in v1)


class _SecondHighestK(nn.Module):
    """2nd-highest of K values using only fixed +-1 weights (no data).

    Identity: x_(2) = max_{i<j} min(x_i, x_j),  and  min(a, b) = a - ReLU(a-b).
    Weights are +1/-1 constants from the pair enumeration (pure combinatorics).
    """
    def __init__(self, K):
        super().__init__()
        self.K = K
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        P = len(pairs)
        D = np.zeros((P, K))      # D_p = x_i - x_j      (pair enumeration, +-1)
        A = np.zeros((P, K))      # A_p = x_i            (pair enumeration, +1)
        M = np.zeros((P, 2 * P))  # M @ [A; R] = A_p - R_p with R = ReLU(D)
        for p, (i, j) in enumerate(pairs):
            D[p, i], D[p, j] = 1.0, -1.0
            A[p, i] = 1.0
            M[p, p] = 1.0
            M[p, P + p] = -1.0
        self.diff = nn.Linear(K, P, bias=False)   # x_i - x_j per pair
        self.sel = nn.Linear(K, P, bias=False)    # x_i per pair
        self.sub = nn.Linear(2 * P, P, bias=False)  # x_i - ReLU(x_i - x_j) = min
        self.mxp = nn.MaxPool1d(P, P)             # max over the C(K,2) pairs
        with torch.no_grad():
            self.diff.weight.copy_(torch.tensor(D, dtype=torch.float32))
            self.sel.weight.copy_(torch.tensor(A, dtype=torch.float32))
            self.sub.weight.copy_(torch.tensor(M, dtype=torch.float32))

    def forward(self, x):                       # x: (..., K) -> (..., 1)
        shp = x.shape
        x = x.reshape(-1, self.K).unsqueeze(1)          # (N, 1, K)
        r = torch.relu(self.diff(x))                    # ReLU(x_i - x_j)
        a = self.sel(x)                                 # x_i
        m = self.sub(torch.cat([a, r], dim=2))          # min(x_i, x_j) per pair
        m = self.mxp(m)                                 # 2nd-highest of K
        return m.reshape(shp[:-1] + (1,))


class Net(torch.nn.Module):
    """Hand-written envelope-spectrum bearing monitor (v1 + restored IR)."""

    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0                    # shaft frequency (Hz)
        o = fault_orders()                 # geometry -> orders (shaft multiples)

        # ---- comb lines, as multiples of shaft frequency (from geometry) ----
        # IR: the impact line BPFI, its 2nd harmonic (impact-train shape), and
        #     the 1st LOWER shaft sideband: the defect orbits with the shaft,
        #     so the impact train is amplitude-modulated at 1*shaft.
        ir = [o["bpfi"], 2.0 * o["bpfi"], o["bpfi"] - 1.0]
        # B: v1 lines -- 2BSF/4BSF are the strong ball lines, the fundamental
        #     BSF is weaker because load-zone entry/exit spreads its energy
        #     into FTF sidebands.  Weights (1,1,0.5) are v1's, kept.
        b = [2.0 * o["bsf"], 4.0 * o["bsf"], o["bsf"]]
        # OR: v1 lines -- a stationary defect gives BPFO and its 2nd harmonic
        #     with comparable strength.
        orl = [o["bpfo"], 2.0 * o["bpfo"]]
        lines = ir + b + orl
        n_ir, n_b, n_or = len(ir), len(b), len(orl)
        self.K, self.n_ir = K, n_ir

        # ---- 1) filter bank: bandpass = (sinc LP(hi) - sinc LP(lo)) * Hamming,
        #          255 taps (~5.3 ms), unit L2 norm (unity gain); channel 2k = +h,
        #          2k+1 = -h so that the pair sum below is |y| (envelope). ----
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d = correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # ---- 2) +1/-1 pair sum -> |y| (full-wave rectification) ----
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # ---- 3) low-pass + decimate: envelope at FENV = FS/POOL = 1500 Hz
        #          (fault lines <= ~600 Hz sit well below the 750 Hz Nyquist) ----
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # ---- 4) Hann-windowed Fourier of the envelope in NPH=8 phases:
        #          ReLU + max over phases approximates |DTFT| (within 8%:
        #          1 - cos(pi/8) ~ 0.076).  Mean term removed to kill the
        #          DC leak of the windowed envelope; /hann.sum() = unity gain. ----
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
        # ---- 5) z-score of the envelope spectrum per band (v1, unchanged).
        #          Note: default eps=1e-5 gives z = (m-mu)/sqrt(sd^2+eps), so
        #          eps is an ABSOLUTE amplitude floor: in a quiet band
        #          (envelope-spectrum sd < sqrt(eps) ~ 3.2e-3) a line must be
        #          strong in absolute terms to reach large z; in an energetic
        #          band it reduces to the usual sigma rule.  Kept as in v1. ----
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # ---- 6) one-hot bins around each line: tolerance = 1% of f0 (shaft
        #          speed uncertainty) + 1 Hz (grid quantization); max over the
        #          slot bins absorbs the residual offset. ----
        slots = []
        for mult in lines:
            f0 = mult * fr
            tol = 0.01 * f0 + 1.0
            slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad repeats last
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # ---- 7) IR: 2nd-highest passband per line (2-band corroboration:
        #          a real impact resonance is wideband), then best line ----
        self.corr2 = _SecondHighestK(K)
        # ---- 8) B / OR: v1 weighted harmonic sums (normalized line strengths)
        #          -- kept identical to v1 since no B/OR examples exist here. ----
        H = np.zeros((2, len(slots)))
        hb = np.array([1.0, 1.0, 0.5]) / 2.5      # v1 weights: 2BSF, 4BSF, BSF
        H[0, n_ir + 0:n_ir + n_b] = hb
        ho = np.array([1.0, 1.0]) / 2.0           # v1 weights: BPFO, 2BPFO
        H[1, n_ir + n_b:n_ir + n_b + n_or] = ho
        self.harm = nn.Linear(len(slots), 2, bias=False)
        # ---- 9) head: Normal = TAU (a-priori 3-sigma rule); each fault logit
        #          is its score, so a fault wins iff its score exceeds TAU ----
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                               # Normal logit = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0                    # identity: logit = score
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))

    def forward(self, x, return_scores=False):            # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                      # (B, K, L)
        z = torch.relu(self.fourier(e))                   # (B, K, F*NPH)
        B, Kc, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * Kc, 1, -1), NPH, NPH).view(B, Kc, self.F)
        zs = self.norm(m)                                 # z-score per band
        g = self.gather(zs).view(B * Kc, 1, -1)
        g = self.slotmax(g).view(B, Kc, self.nh)          # z of each line per band
        # IR: per line -> 2nd-highest passband; then best of the IR lines
        gir = g[:, :, :self.n_ir].permute(0, 2, 1)        # (B, n_ir, K)
        ir = self.corr2(gir.reshape(B * self.n_ir, K)).view(B, self.n_ir, 1)
        ir = ir.squeeze(2).max(dim=1).values              # (B,)
        # B / OR: v1 weighted sums, best passband
        bo = self.harm(g).max(dim=1).values               # (B, 2) = [B, OR]
        sc = torch.stack([ir, bo[:, 0], bo[:, 1]], dim=1) # (B, 3) = [IR, B, OR]
        out = self.head(sc)                               # (B, 4) = [N, IR, B, OR]
        return (out, sc) if return_scores else out


def n_params(net):
    return sum(p.numel() for p in net.parameters())
