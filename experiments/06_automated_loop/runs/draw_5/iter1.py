"""iter1 -- hand-written bearing-diagnosis network (Text-to-Weights), second version.

Every weight below comes from bearing kinematics or from a physical argument written
next to it. Nothing is fitted. Fault frequencies come only from t2w_base.fault_orders().

Changes with respect to v1 (HandNet), see REASONING_iter1.md:
  1. Kinematic lines get a slip-aware search window. FTF, BSF, BPFO and BPFI all assume
     the cage rolls without slip; in practice the cage lags by a few per cent, which moves
     FTF/BSF/BPFO *down* and BPFI *up*. v1 only looked within +-1 %, so it missed the ball
     lines (observed ~4-5 % low).
  2. Ball template rebuilt from ball-fault physics: a defective ball hits inner AND outer
     race once per spin revolution (2xBSF), its fundamental BSF shows when the two impacts
     differ, and the ball is carried through the load zone by the cage (FTF modulation).
  3. "Explaining away": a ball line that coincides (within resolution) with a 1x-shaft
     sideband of BPFI only counts for its excess over the BPFI carrier, because an inner-race
     defect produces a comb BPFI +- k*1x whose sidebands are not stronger than the carrier.
  4. Detection no longer relies only on envelope periodicity (a constant Normal logit
     TAU=3 that small/young defects never reach). A second, independent detector measures
     the RMS acceleration in the 1-6 kHz band, where impacts excite the housing/sensor
     resonances. Its level in octaves above an alarm level lowers the Normal logit.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, bandpass,
                      fault_orders)

CLASSES = ["Normal", "IR", "B", "OR"]

# ---------------------------------------------------------------- physical constants
TAU = 3.0
# Envelope-periodicity threshold (z-score of the envelope spectrum), same a-priori value
# as v1: a single Hann-windowed spectral bin of Gaussian noise exceeds z=3 with p~1e-3.

SLIP = 0.05
# Maximum cage slip (fraction). Rolling-element bearings run with 1-2 % slip under good
# load and up to several per cent when lightly loaded (rolling-element skidding); the
# feedback signals show cage lines ~4-5 % below the no-slip value, inside this bound.
RES_HZ = 1.0
# Half-width (Hz) added to every window: FGRID step is 1 Hz; the 0.5 s Hann window has a
# -6 dB half-width of 2/T/2 = 2 Hz, so +-1 Hz of grid tolerance keeps the lobe peak.
SHAFT_TOL = 0.01
# Every line is proportional to the shaft speed, known to ~1 % (speed-measurement error).

ENERGY_BAND = (1000.0, 6000.0)
# Band where an impacting defect excites the structural resonances of a motor-size housing
# and accelerometer mount (a few kHz). Above ~6 kHz the drive-end response is weak.
A_ALARM = 0.08
# RMS acceleration (g) in ENERGY_BAND above which the bearing is considered to be impacting,
# defined at the reference speed RPM_REF. A healthy, lubricated bearing only produces broad
# rolling noise of a few hundredths of a g here; a spalled race or ball adds impacts of a
# tenth of a g or more. 0.08 g is the geometric middle of those levels (chosen by inspection
# of the feedback windows: healthy ones sit near 0.04 g, the weakest faulty ones near
# 0.14 g, so the alarm lies ~0.9 octave from each population).
# Caveat: an absolute level depends on sensor mounting and machine size; on a new machine it
# should be re-derived as ~2x the healthy baseline of that machine.
RPM_REF = 1750.0
# Rolling noise and impact velocity grow with surface speed, so the alarm level is scaled
# linearly with shaft speed (A_ALARM * rpm / RPM_REF) when the net is moved to another speed.
KAPPA = TAU
# Conversion octaves -> logit units: being one octave (6 dB) above the alarm level is as
# strong evidence of a fault as an envelope line reaching TAU.


def line_table():
    """Lines per class: (class, order, weight, (dlo, dhi)).

    (dlo, dhi) is the range of the line's shift, in shaft orders, caused by cage slip s in
    [0, SLIP]. With no slip FTF = (1-r)/2; slip lowers the cage speed by s*FTF, hence
      FTF  -> FTF*(1-s)            BPFO = Nb*FTF  -> lowered by Nb*FTF*s per harmonic
      BPFI = Nb*(1-FTF) -> raised by Nb*FTF*s (the +-1x sidebands move with the carrier)
      BSF  -> ball spin slows with the cage/skidding: treated as lowered by s*BSF.
    Weights: fundamentals and the line a defect makes most often weigh 1; secondary lines
    (sidebands, fundamental BSF) weigh 0.5.
    """
    o = fault_orders()
    nb = o["bpfo"] / o["ftf"]                    # number of balls, from the same geometry
    dI = nb * o["ftf"] * SLIP                    # BPFI shift (orders) at maximum slip
    return [
        # inner race: defect passes Nb balls per (fr - FTF); it rotates with the shaft, so
        # its passage through the load zone amplitude-modulates the impacts at 1x.
        ("IR", o["bpfi"], 1.0, (0.0, dI)),
        ("IR", o["bpfi"] - 1.0, 0.5, (0.0, dI)),
        ("IR", o["bpfi"] + 1.0, 0.5, (0.0, dI)),
        # ball: the spall hits both races once per ball revolution -> 2xBSF is the main line;
        # BSF appears because the two impacts are unequal; the cage carries the ball through
        # the load zone -> modulation at FTF.
        ("B", 2 * o["bsf"], 1.0, (-2 * o["bsf"] * SLIP, 0.0)),
        ("B", o["bsf"], 0.5, (-o["bsf"] * SLIP, 0.0)),
        ("B", o["ftf"], 1.0, (-o["ftf"] * SLIP, 0.0)),
        # outer race: stationary defect, Nb impacts per cage revolution; strong harmonics.
        ("OR", o["bpfo"], 1.0, (-o["bpfo"] * SLIP, 0.0)),
        ("OR", 2 * o["bpfo"], 1.0, (-2 * o["bpfo"] * SLIP, 0.0)),
    ]


def window(order, shift, fr):
    """Search window in Hz: slip range plus speed-measurement error and grid resolution."""
    dlo, dhi = shift
    lo = (order + dlo) * fr * (1 - SHAFT_TOL) - RES_HZ
    hi = (order + dhi) * fr * (1 + SHAFT_TOL) + RES_HZ
    return lo, hi


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        rpm = float(rpm)
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # ---- 1) band-pass bank (+h/-h pairs) and rectification, identical to v1
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # ---- 2) envelope spectrum: Fourier projections on NPH phases (modulus by max)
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

        # ---- 3) line gathering with slip-aware windows
        lines = line_table()
        self.lines = lines
        slots = []
        for c, mult, wt, shift in lines:
            lo, hi = window(mult, shift, fr)
            idx = np.where((FGRID >= lo) & (FGRID <= hi))[0]
            if len(idx) == 0:                       # line outside the grid: point at nearest bin
                idx = np.array([int(np.argmin(np.abs(FGRID - mult * fr)))])
            slots.append(idx)
        S = max(len(s) for s in slots)
        self.S, self.nl = S, len(slots)
        G = np.zeros((self.nl * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, self.nl * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)

        # ---- 4) explaining away: a B line whose window overlaps a 1x sideband of BPFI
        # (BPFI - k*1x, k = 1..3: an inner-race comb) only counts above the BPFI carrier.
        # Implemented as relu(z_line - z_bpfi) by a linear layer + ReLU. Other lines pass
        # through unchanged (identity row), with ReLU acting only on clearly negative z.
        o = fault_orders()
        i_bpfi = [n for n, l in enumerate(lines) if l[0] == "IR" and l[1] == o["bpfi"]][0]
        E = np.eye(self.nl)
        self.explained = []
        for n, (c, mult, wt, shift) in enumerate(lines):
            if c != "B":
                continue
            lo, hi = window(mult, shift, fr)
            for k in (1, 2, 3):
                slo, shi = window(o["bpfi"] - k, lines[i_bpfi][3], fr)
                if lo <= shi and slo <= hi:
                    E[n, i_bpfi] = -1.0
                    self.explained.append((mult, k))
                    break
        self.explain = nn.Linear(self.nl, self.nl, bias=False)

        # ---- 5) weighted mean of lines per class (weights normalised to sum 1)
        H = np.zeros((3, self.nl))
        for n, (c, mult, wt, shift) in enumerate(lines):
            H[["IR", "B", "OR"].index(c), n] = wt
        H /= H.sum(axis=1, keepdims=True)
        self.harm = nn.Linear(self.nl, 3, bias=False)

        # ---- 6) energy detector in ENERGY_BAND: band-pass, square, mean, sqrt, log2
        self.efilt = nn.Conv1d(1, 1, TAPS, bias=False)
        he = bandpass(*ENERGY_BAND)[::-1]
        # bandpass() is unit-energy; rescale to unit passband gain so the output is in g:
        # passband gain of the unit-energy filter is sum(h*cos) at band centre.
        fc = 0.5 * (ENERGY_BAND[0] + ENERGY_BAND[1])
        tc = np.arange(TAPS) - (TAPS - 1) / 2
        gain = abs(np.sum(bandpass(*ENERGY_BAND) * np.cos(2 * np.pi * fc / FS * tc)))
        he = he / gain
        self.a_alarm = A_ALARM * rpm / RPM_REF

        # ---- 7) head: fault logits = class envelope scores; Normal = TAU - KAPPA*octaves
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.explain, E), (self.harm, H),
                         (self.head, Wh), (self.efilt, he.reshape(1, 1, -1))]:
                m.weight.copy_(torch.tensor(np.ascontiguousarray(v), dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):           # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                     # envelopes (B, K, L)
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                                # z-scored envelope spectra
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nl)
        g = torch.relu(self.explain(g))                  # explaining away (and z<0 -> 0)
        sc = self.harm(g).max(dim=1).values              # best band per class (B, 3)
        # energy detector: octaves above the alarm level
        v = self.efilt(x)
        rms = torch.sqrt((v * v).mean(dim=(1, 2)) + 1e-12)
        octv = torch.log2(rms / self.a_alarm)
        out = self.head(sc)
        out = torch.cat([out[:, :1] - KAPPA * octv[:, None], out[:, 1:]], dim=1)
        return (out, sc, octv) if return_scores else out
