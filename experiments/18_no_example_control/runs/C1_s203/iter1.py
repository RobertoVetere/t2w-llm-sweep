"""iter1: hand-written bearing-diagnosis network (Text-to-Weights), revision 1 of v1.

Same architecture and same physics as t2w_base.HandNet (envelope analysis):
  band-pass bank -> |.| -> low-pass/decimate -> Fourier magnitude -> per-band z-score
  -> pick bins around each fault frequency -> combine harmonics per class -> max over bands.

Only change versus v1: how the ball (B) class accumulates evidence.
  * Template: BSF is now a primary line (weight 1), like 2xBSF, instead of 0.5.
  * Lines: each harmonic's z-score is centred on its expected value under noise (the
    expected maximum of n_eff standardised Rayleigh variables, closed form), and the
    centred lines are combined as a weighted Stouffer sum sum(w*(z-mu0))/sqrt(sum w^2),
    instead of the weighted mean sum(w*z)/sum(w). Under noise this is a unit-variance
    z-score, so TAU = 3 keeps its "3 sigma" meaning.
  * Bands: the B score is the max over single bands AND over adjacent-band pairs combined
    by Stouffer ((s_k + s_k+1)/sqrt 2): a ball impact is broadband and excites
    neighbouring structural resonances together, while noise in disjoint bands is
    independent.
IR and OR are untouched (same template, same weighted mean, same threshold TAU),
so v1 behaviour on those classes is preserved exactly.
Every fault frequency comes from t2w_base.fault_orders().
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID,
                      NPH, TAU, CLASSES)


def templates():
    """(class, [(multiple of shaft speed, weight)], combination rule)."""
    o = fault_orders()
    return {
        # IR and OR: identical to v1. Race defects give strong, regular impacts every
        # passage, so each harmonic alone is already strong; the weighted mean is kept.
        "IR": ([(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)], "mean"),
        "OR": ([(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)], "mean"),
        # B: a spalled ball touches the inner race and the outer race once each per spin
        # revolution, giving 2xBSF. The two contacts are NOT equal (inner contact is
        # convex-convex with higher Hertzian stress and different transfer path than the
        # conformal outer contact), so the two impacts per revolution differ in size and
        # the fundamental BSF does not cancel: it is as primary as 2xBSF (weight 1, was 0.5).
        # 4xBSF: higher envelope harmonics decay with the impact width -> half weight.
        # 3xBSF is deliberately not used: 3*BSF ~ 7.07x lies within tolerance distance of
        # 2xBPFO ~ 7.17x and would make B fire on outer-race faults.
        "B": ([(o["bsf"], 1.0), (2 * o["bsf"], 1.0), (4 * o["bsf"], 0.5)], "stouffer"),
    }


# Envelope record length: the Fourier cell width is 1/T_ENV Hz.
T_ENV = ((WIN - TAPS + 1) // POOL) / FENV


def null_slot_mean(tol):
    """Expected value, under noise, of a slot = max of the z-scored envelope spectrum over
    [f0 - tol, f0 + tol]. Noise envelope-spectrum magnitudes are Rayleigh distributed; the
    interval contains n_eff = 1 + floor(2*tol*T_ENV) independent Fourier cells (cells are
    1/T_ENV Hz wide; at least one). E[max of n iid Rayleigh(1)] has the closed form
    sqrt(pi/2) * sum_k C(n,k) (-1)^(k+1) / sqrt(k); it is standardised with the Rayleigh
    mean sqrt(pi/2) and std sqrt(2 - pi/2), matching the z-scoring of the LayerNorm."""
    n = int(1 + math.floor(2 * tol * T_ENV))
    emax = math.sqrt(math.pi / 2) * sum(math.comb(n, k) * (-1) ** (k + 1) / math.sqrt(k)
                                        for k in range(1, n + 1))
    return (emax - math.sqrt(math.pi / 2)) / math.sqrt(2 - math.pi / 2)


def combine_weights(ws, rule):
    ws = np.asarray(ws, dtype=float)
    if rule == "mean":
        # v1 rule: weighted mean of per-harmonic z-scores.
        return ws / ws.sum()
    # Stouffer rule: per-harmonic z-scores come from disjoint spectral bins, so under
    # healthy (noise-only) conditions they are ~independent with ~unit variance; once each
    # is centred on its noise mean (bias, see null_slot_mean), the weighted sum divided by
    # sqrt(sum w^2) is again a zero-mean unit-variance z-score. Thus the
    # same a-priori threshold TAU keeps the same false-alarm meaning, while a fault whose
    # energy is spread over several moderate lines (typical of ball defects: the defect
    # rolls in and out of contact as the ball spins and tilts, so impacts are weak and
    # intermittent, and their energy is split between BSF and 2xBSF) accumulates evidence
    # instead of being averaged down.
    return ws / math.sqrt((ws ** 2).sum())


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (ReLU of the pair = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass and decimate: envelope sampled at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections in NPH phases, Hann window, DC removed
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
        # 5) bin selection: S one-hot slots per (class, harmonic)
        tpl = templates()
        slots, harm_w, harm_b = [], [], []
        for c in ["IR", "B", "OR"]:
            lines, rule = tpl[c]
            hw, mu = [], []
            for mult, wt in lines:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0            # v1 tolerance: 1 % slip + 1 Hz grid step
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
                mu.append(null_slot_mean(tol))
            cw = combine_weights(hw, rule)
            harm_w.append(cw)
            # bias: v1 classes (mean rule) get none, exactly as v1. Stouffer classes are
            # centred: subtract sum(cw * mu0) so that noise gives a zero-mean score.
            harm_b.append(0.0 if rule == "mean" else -float(np.dot(cw, mu)))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=True)
        # adjacent-band Stouffer for the classes that use the Stouffer rule (B):
        # (s_k + s_k+1) / sqrt(2) is again unit-variance when bands are independent.
        self.stouffer_cls = [c for c, name in enumerate(["IR", "B", "OR"]) if tpl[name][1] == "stouffer"]
        self.bandpair = nn.Conv1d(1, 1, 2, bias=False)
        bp = np.full((1, 1, 2), 1.0 / math.sqrt(2.0))
        # 6) logits: Normal = constant TAU (a-priori z threshold, unchanged from v1)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh), (self.bandpair, bp)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.harm.bias.copy_(torch.tensor(harm_b, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        best = sc.max(dim=1).values                     # best single band (v1 rule)
        if self.stouffer_cls:
            cols = []
            for c in range(3):
                if c in self.stouffer_cls:
                    s = sc[:, :, c].unsqueeze(1)                       # (B, 1, K)
                    pair = self.bandpair(s).squeeze(1).max(dim=1).values
                    cols.append(torch.maximum(best[:, c], pair))
                else:
                    cols.append(best[:, c])
            best = torch.stack(cols, dim=1)
        sc = best
        out = self.head(sc)
        return (out, sc) if return_scores else out
