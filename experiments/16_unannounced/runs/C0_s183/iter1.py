"""iter1: hand-written bearing-fault network (Text-to-Weights), successor of v1 (t2w_base.HandNet).

Same envelope-analysis pipeline as v1 (band-pass bank -> |.| -> low-pass/decimate -> Fourier
modulus -> per-band z-score -> bin gathering -> harmonic templates -> max over bands -> logits).

Change with respect to v1: v1 only had a template for B (ball); its IR and OR rows were all zeros,
so an inner-race (or outer-race) fault could never beat the constant Normal logit. iter1 adds
physically derived templates for IR and OR. Nothing is fitted to data.
"""
import numpy as np
import torch
import torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)


def templates():
    """class -> [(multiple of shaft speed, weight)].

    Weights act as a matched filter: proportional to the expected relative amplitude of each
    envelope line. Lines are chosen so that no line of one class falls inside the gathering
    window (+-1 % +1 Hz) or the Hann main lobe (+-2 bins = +-4 Hz) of a line of another class
    or of the healthy 1x..4x shaft lines at 1700-1800 rpm.
    """
    o = fault_orders()
    # IR: the defect rotates with the shaft, so it passes through the (fixed) load zone once per
    # revolution: the impact train at BPFI is amplitude-modulated at 1x -> lines BPFI and BPFI+-1x.
    # For modulation depth m the sidebands are m/2 of the carrier; partial load-zone modulation
    # m ~ 0.5 gives sideband weight 0.25. 2xBPFI (10.83x) is NOT used: it sits ~0.075x (~2 Hz)
    # from 3xBPFO (10.755x), inside the gathering tolerance, so it would make OR faults look IR.
    # Line BPFI-1x (4.415x) is 0.3x (~9 Hz) from 2xBSF (4.713x) and 0.415x (~12 Hz) from the
    # healthy 4x shaft line: outside tolerance + main lobe.
    ir = [(o["bpfi"], 1.0), (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)]
    # OR: stationary defect, always in the load zone -> no 1x modulation; envelope of a periodic
    # impact train has harmonics of BPFO with amplitudes decaying with order (impulse response
    # of finite duration): weights 1, 1/2, 1/4. 3xBPFO is skipped (collides with 2xBPFI, see
    # above). BPFO (3.585x) is 0.415x (~12 Hz) from the healthy 4x shaft line.
    orc = [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5), (4 * o["bpfo"], 0.25)]
    # B: unchanged from v1 (ball spin hits both races -> 2xBSF dominant).
    b = [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)]
    return {"IR": ir, "B": b, "OR": orc}


FAULTS = ["IR", "B", "OR"]          # score order == logits 1..3


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (unchanged from v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]                 # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+y)+ReLU(-y) = |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (unchanged)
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
        # 5) bin gathering: for every (class, line) S one-hot slots over the tolerance window
        tpl = templates()
        slots, harm_w, owner = [], [], []
        for c, name in enumerate(FAULTS):
            hw = []
            for mult, wt in tpl[name]:
                f0 = mult * fr
                # tolerance: 1 % for speed/slip uncertainty (rolling elements slip 1-2 %) + 1 Hz
                # for the grid step; same as v1
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                owner.append(c)
                hw.append(wt)
            # normalise by the sum of weights so a score is a weighted mean of z-scores and the
            # same threshold TAU applies to every class
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((len(FAULTS), len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), len(FAULTS), bias=False)
        # 6) logits: Normal = constant TAU (z-score 3: a 3-sigma line in the envelope spectrum is
        # the classical a-priori detection level, kept from v1); fault logit = its template score
        self.head = nn.Linear(len(FAULTS), 4)
        Wh = np.zeros((4, len(FAULTS)))
        bh = np.zeros(4)
        bh[0] = TAU
        for c in range(len(FAULTS)):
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
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
