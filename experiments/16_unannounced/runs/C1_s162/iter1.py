"""iter1: hand-written bearing-fault network (Text-to-Weights), successor of v1 (t2w_base.HandNet).

Same front end as v1 (band-pass bank -> rectification -> envelope at 1500 Hz -> envelope
spectrum -> per-band z-score). What changes is the decision stage:

  v1 only had a template for B; the IR and OR logits were constant 0, so an inner-race
  fault could never be reported. iter1 adds:
    * IR template: BPFI line + shaft-rate modulation (BPFI +/- fr sidebands and 1x line),
      the 1x evidence being gated by the BPFI line (soft AND) so that a pure 1x
      component (unbalance, looseness) can never raise IR on its own.
    * OR template: BPFO and its harmonics, no modulation (outer race is fixed in the load zone).
  The B template, the z threshold TAU = 3 and the Normal logit are unchanged from v1.

All fault frequencies come from t2w_base.fault_orders() (bearing geometry) times the shaft speed.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)


def slot_bins(f0):
    # Same tolerance as v1: 1 % of the line (speed uncertainty / slip of a rolling element
    # bearing is of the order of 1 %) plus 1 Hz (grid spacing of FGRID).
    tol = 0.01 * f0 + 1.0
    return np.where(np.abs(FGRID - f0) <= tol)[0]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        o = fault_orders()
        self.K = K
        # ---- 1) band-pass bank, +h/-h pairs (identical to v1) ----
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]                 # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # ---- 2) relu(+h) + relu(-h) = |y| : rectification (identical to v1) ----
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # ---- 3) low pass + decimation to the envelope rate FENV (identical to v1) ----
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # ---- 4) Hann-windowed Fourier projections in NPH phases, DC removed (identical to v1) ----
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score of each band's envelope spectrum

        # ---- 5) spectral lines to look at (all = order from geometry x shaft speed) ----
        lines = {
            # B: unchanged from v1. A ball spins and hits both races -> 2xBSF dominant.
            "2bsf": 2 * o["bsf"], "4bsf": 4 * o["bsf"], "bsf": o["bsf"],
            # IR: the defect rotates with the shaft, so its impacts at BPFI are amplitude
            # modulated once per revolution as it passes through the load zone ->
            # envelope lines at BPFI, BPFI +/- 1x, and at 1x itself.
            "bpfi": o["bpfi"], "bpfi_m": o["bpfi"] - 1.0, "bpfi_p": o["bpfi"] + 1.0, "1x": 1.0,
            # OR: the outer race is fixed, the defect sits in the load zone -> unmodulated
            # train at BPFO with its harmonics.
            "bpfo": o["bpfo"], "2bpfo": 2 * o["bpfo"], "3bpfo": 3 * o["bpfo"],
        }
        self.names = list(lines)
        slots = [slot_bins(m * fr) for m in lines.values()]
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0  # pad by repeating a bin of the slot
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)                 # strongest bin within the tolerance
        ix = {n: i for i, n in enumerate(self.names)}
        self.ix = ix

        # ---- 6) class scores = weighted mean of z over the template features ----
        # Feature vector = [z of each line] + [sideband, gated_1x] (IR-specific, built in forward):
        #   sideband = max(z(BPFI-fr), z(BPFI+fr))   one sideband is enough: the two sidebands
        #              have unequal amplitude depending on the phase of the load-zone modulation.
        #   gated_1x = min(z(1x), z(BPFI))           1x counts as IR evidence only as far as the
        #              BPFI carrier exists; a 1x line alone is unbalance/looseness, not IR.
        nf = self.nh + 2
        self.i_sb, self.i_g1 = self.nh, self.nh + 1
        H = np.zeros((3, nf))
        # B (row 1 -> logit 2, as in v1): v1 weights 1, 1, 0.5 (2xBSF and 4xBSF primary, BSF secondary), normalised.
        hb = {"2bsf": 1.0, "4bsf": 1.0, "bsf": 0.5}
        for n, v in hb.items():
            H[1, ix[n]] = v / sum(hb.values())
        # IR (row 0 -> logit 1): carrier BPFI weight 1, each modulation evidence 0.5 (secondary, as BSF in v1).
        hi = {ix["bpfi"]: 1.0, self.i_sb: 0.5, self.i_g1: 0.5}
        for c, v in hi.items():
            H[0, c] = v / sum(hi.values())
        # OR (row 2 -> logit 3): fundamental weight 1, harmonics 0.5 each (impulse train -> harmonics, weaker
        # after the envelope low-pass/Hann), normalised.
        ho = {"bpfo": 1.0, "2bpfo": 0.5, "3bpfo": 0.5}
        for n, v in ho.items():
            H[2, ix[n]] = v / sum(ho.values())
        self.harm = nn.Linear(nf, 3, bias=False)
        # ---- 7) logits: Normal = constant TAU (z = 3, a-priori significance level, as v1);
        #          fault c = its template score, so a fault wins when its mean z exceeds 3. ----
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

    def forward(self, x, return_scores=False):            # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                      # (B, K, L) envelope
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                                 # z-scored envelope spectrum per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        ix = self.ix
        sb = torch.maximum(g[..., ix["bpfi_m"]], g[..., ix["bpfi_p"]])
        car, one = g[..., ix["bpfi"]], g[..., ix["1x"]]
        g1 = car - torch.relu(car - one)                  # = min(carrier, 1x)  (soft AND)
        feat = torch.cat([g, sb.unsqueeze(-1), g1.unsqueeze(-1)], dim=-1)
        sc = self.harm(feat)                              # (B, K, 3)
        sc = sc.max(dim=1).values                         # best band (resonance unknown a priori)
        out = self.head(sc)
        return (out, sc) if return_scores else out
