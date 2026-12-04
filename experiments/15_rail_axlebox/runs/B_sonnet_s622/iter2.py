"""iter2 (iter1 + envelope-rate extension for high speed): v1 (t2w_base.HandNet) + amplitude invariance + cage-rate (FTF) branch for rolling-element faults.

OBSERVATIONS (see REASONING_iter1.md)
 a) v1 z-scores the envelope spectrum with LayerNorm(eps=1e-5); real signals have std ~4e-3, so the spectrum
    variance (~1e-8) is far below eps and every score is shrunk ~20-100x -> always 'Normal'.
    Fix: unit-RMS chunks (gain invariance) and eps=1e-12 (numerical guard only).
 b) Once v1 works, the roller-fault window shows BPFO and 2xBPFO lines in 6-16 kHz (so v1 says OR) but also a cage-rate
    (FTF) modulation line in 3-6 kHz.  Physics: an outer-race defect is fixed in the load zone -> constant impact
    amplitude, no cage-rate line; an inner-race defect rotates with the shaft -> 1x sidebands; only a defective rolling
    element passes the load zone once per cage turn -> amplitude modulated at FTF.  FTF (1.4-14 Hz for 200-2000 rpm) is
    not resolvable in 0.5 s chunks (resolution 2 Hz), so a 4 s whole-window branch is added.
"""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb

# --- cage-rate branch constants -------------------------------------------------------------------------------
T_WIN = tb.WIN_DEPLOY / tb.FS          # 4 s -> frequency resolution 1/T = 0.25 Hz
LINE_HW = 0.5      # Hz, half width of the line search: Hann main lobe is +-2/T = 0.5 Hz
FLOOR_LO, FLOOR_HI = 1.0, 3.0   # Hz away from the line: local noise floor (outside the Hann main lobe, still local)
DF = 0.125         # Hz, frequency grid step (T/2 oversampling)
# Spectral line over local floor for a noise-only Rayleigh spectrum: max of ~8 correlated bins is ~2.5-3x the mean;
# a 1.5x margin gives 4.  Ratio excess above it is the evidence (same units as a z-score: peak above floor).
RATIO_THR = 4.0
FIRST_BAND = 1     # skip the 1-3 kHz band: below the bearing resonances, dominated by machine/structure noise and
                   # cage-rate rattle that is present on healthy axleboxes (ratios up to 7.5 on the healthy cases)
CAGE_GAIN = 1.0    # ratio-excess is in z-score-like units, same as v1 class scores -> weight 1


class CageBranch(nn.Module):
    """Whole-window envelope spectrum of the v1 filter bank; line at FTF over local floor, max over bands>=FIRST_BAND."""
    def __init__(self, v1, rpm):
        super().__init__()
        self.v1 = v1
        fr = rpm / 60.0
        f0 = tb.fault_orders()["ftf"] * fr                    # cage rate in Hz, from the bearing geometry
        L = (tb.WIN_DEPLOY - tb.TAPS + 1) // v1.pool.kernel_size[0]   # whole-window envelope length
        tt = np.arange(L) / (tb.FS / v1.pool.kernel_size[0])   # envelope sample times
        hann = np.hanning(L)
        d = np.arange(-FLOOR_HI, FLOOR_HI + 1e-9, DF)
        d = d[(f0 + d) > 0.5]                                  # keep positive frequencies away from DC leakage
        fq = f0 + d
        # DC removed per band in forward; Hann-windowed Fourier cos / sin projections
        C = np.cos(2 * np.pi * fq[:, None] * tt[None]) * hann / hann.sum()
        S = np.sin(2 * np.pi * fq[:, None] * tt[None]) * hann / hann.sum()
        self.fc = nn.Linear(L, len(fq), bias=False)
        self.fs = nn.Linear(L, len(fq), bias=False)
        line = (np.abs(d) <= LINE_HW).astype(np.float32)
        floor = ((np.abs(d) > FLOOR_LO) & (np.abs(d) <= FLOOR_HI)).astype(np.float32)
        self.register_buffer("line", torch.tensor(line))
        self.register_buffer("floor", torch.tensor(floor / floor.sum()))
        with torch.no_grad():
            self.fc.weight.copy_(torch.tensor(C, dtype=torch.float32))
            self.fs.weight.copy_(torch.tensor(S, dtype=torch.float32))

    def forward(self, x):                       # x: (B,1,192000) unit-RMS
        v = self.v1
        e = v.pool(v.absum(torch.relu(v.fb(x))))              # (B,K,L) envelopes at 1500 Hz
        e = e - e.mean(-1, keepdim=True)
        mag = torch.sqrt(self.fc(e) ** 2 + self.fs(e) ** 2 + 1e-24)   # (B,K,F)
        peak = (mag * self.line).max(-1).values               # line amplitude
        flo = (mag * self.floor).sum(-1)                      # local floor (mean magnitude)
        ratio = (peak / (flo + 1e-12))[:, FIRST_BAND:]
        return torch.relu(ratio.max(-1).values - RATIO_THR)   # (B,) cage-rate evidence


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        # v1's envelope-spectrum grid stops at 600 Hz; at high speed 3xBPFI exceeds it (2000 rpm: ~880 Hz) and v1 cannot
        # even be built.  Extend the grid to cover the highest template line + 2 % tolerance + 1 Hz (envelope fs 1500 Hz
        # -> Nyquist 750 Hz caps it).
        top = max(m for v in tb.templates().values() for m, _ in v) * rpm / 60.0 * 1.02 + 2.0
        # Envelope sample rate must exceed 2x the highest template line (Nyquist), with 10 % margin for the box-car
        # low-pass roll-off: POOL = FS / (2*1.1*top), integer, never above v1's own 32 (so <=~1300 rpm is unchanged).
        pool = int(min(tb.POOL, max(4, math.floor(tb.FS / (2.2 * top)))))
        old = (tb.FGRID, tb.POOL, tb.FENV)
        tb.POOL, tb.FENV = pool, tb.FS / pool
        tb.FGRID = np.arange(5.0, max(600.0, min(top, 0.5 * tb.FENV / 1.1)) + 1e-9, 1.0)
        try:
            self.v1 = tb.HandNet(rpm)      # all fault frequencies from tb.fault_orders() via tb.templates()
        finally:
            tb.FGRID, tb.POOL, tb.FENV = old
        self.v1.norm.eps = 1e-12           # guard only; z-score must be scale free
        self.cage = CageBranch(self.v1, rpm)

    @staticmethod
    def _unit(x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)   # gain invariance

    def forward(self, x):
        B, _, N = x.shape
        W = tb.WIN
        k = N // W
        c = self._unit(x[:, :, :k * W].reshape(B * k, 1, W))
        logits = self.v1(c).reshape(B, k, -1).mean(1)            # v1 per 0.5 s chunk, averaged
        ev = self.cage(self._unit(x[:, :, :k * W]))              # (B,)
        # Cage-rate modulation => the BPFO/BSF content belongs to a rolling element: B gains, OR (stationary defect,
        # no cage modulation) loses the same amount.
        delta = CAGE_GAIN * ev
        return logits + torch.stack([0 * delta, 0 * delta, delta, -delta], dim=1)
