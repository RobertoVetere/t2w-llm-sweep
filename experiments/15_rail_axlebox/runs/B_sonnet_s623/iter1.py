"""iter1: v1 (unchanged, per 0.5 s chunk, logits averaged) + a cage-frequency (FTF) rolling-element branch on the full 4 s window.

Why: a roller defect is not seen at BSF/2xBSF by the envelope of 0.5 s chunks (resolution 2 Hz, lowest grid bin 5 Hz) but the
defective roller enters the load zone once per cage revolution, so the impact train is amplitude modulated at FTF
(0.41 x shaft; 3.4 Hz at 500 rpm, 1.4 Hz at 200 rpm). That needs the whole 4 s window (resolution 0.25 Hz) and a grid that
starts below FTF. Every frequency comes from t2w_base.fault_orders().
"""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders, bandpass, FS, POOL, FENV, BANDS

CAGE_BANDS = BANDS[1:4]     # 3-6, 6-10, 10-16 kHz: resonance bands. The 1-3 kHz band is excluded (structure / 1x-shaft content
                            # gave spurious low-frequency peaks in healthy windows); 16-22 kHz excluded (low SNR).
DF = 0.25                   # Hz grid step = 1/T for T = 4 s (Fourier resolution of the full window)
TOL_REL, TOL_ABS = 0.03, 0.25   # search +-3 % of FTF (speed slip / cage slip) but at least one grid bin
S_THR = 4.0                 # peak/median ratio above which a cage line is declared. Noise: max of ~5 bins of a spectrum
                            # normalised by its median is <= ~3.5 by chance (Rayleigh), so 4 is the first clearly non-random ratio.
S_GAIN = 1.0                # logit_B = S_GAIN*(s - S_THR) + TAU: equals the Normal logit TAU at s = S_THR, then rises 1 per unit.


class CageBranch(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        K = len(CAGE_BANDS)
        self.K = K
        # bandpass pairs (+h, -h): relu(+)+relu(-) = |.| (rectification), as in v1
        self.fb = nn.Conv1d(1, 2 * K, tb.TAPS, bias=False)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        w = np.zeros((2 * K, 1, tb.TAPS)); a = np.zeros((K, 2 * K, 1))
        for k, (lo, hi) in enumerate(CAGE_BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h; w[2 * k + 1, 0] = -h
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (tb.WIN_DEPLOY - tb.TAPS + 1) // POOL
        self.L = L
        # Fourier grid 0.5 Hz .. 12 shaft orders (reference region for the noise floor)
        fmax = 12 * fr
        freqs = np.arange(2, int(fmax / DF) + 1) * DF
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        C = np.cos(2 * np.pi * freqs[:, None] * tt[None]) * hann / hann.sum()
        Sn = np.sin(2 * np.pi * freqs[:, None] * tt[None]) * hann / hann.sum()
        self.fourier = nn.Linear(L, 2 * len(freqs), bias=False)
        self.nf = len(freqs)
        f0 = o["ftf"] * fr
        m = (np.abs(freqs - f0) <= max(TOL_REL * f0, TOL_ABS)).astype(np.float32)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
            self.fourier.weight.copy_(torch.tensor(np.concatenate([C, Sn]), dtype=torch.float32))
        self.register_buffer("mask", torch.tensor(m))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                                   # (B,1,192000) -> (B,) score s
        e = self.pool(self.absum(torch.relu(self.fb(x))))   # envelope (B,K,L)
        e = e - e.mean(-1, keepdim=True)                    # remove DC
        z = self.fourier(e)
        mag = torch.sqrt(z[..., :self.nf] ** 2 + z[..., self.nf:] ** 2 + 1e-20)   # envelope spectrum modulus
        med = mag.median(dim=-1, keepdim=True).values       # noise floor
        peak = (mag * self.mask).amax(-1, keepdim=True)     # strongest line near FTF
        ratio = (peak / med).squeeze(-1)                    # (B,K)
        # a real defect excites every resonance band: take the median over bands (robust to one contaminated band)
        return ratio.median(dim=-1).values


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = tb.Net(rpm)           # unchanged deployed network: IR / B(BSF) / OR behaviour preserved
        self.cage = CageBranch(rpm)

    def forward(self, x):
        out = self.v1(x)
        s = self.cage(x)
        add = torch.relu(S_GAIN * (s - S_THR))             # only raises B above the Normal logit when s > S_THR
        # B logit = max(v1 B logit, TAU + add) so that a cage line makes B overtake Normal (TAU) only when s > S_THR
        b = torch.where(s > S_THR, torch.maximum(out[:, 2], tb.TAU + add), out[:, 2])
        return torch.cat([out[:, :2], b[:, None], out[:, 3:]], dim=1)
