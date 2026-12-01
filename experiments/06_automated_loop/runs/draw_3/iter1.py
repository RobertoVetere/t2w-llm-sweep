"""iter1: hand-written bearing diagnosis network, revised by reasoning (no fitting).

Changes with respect to v1 (t2w_base.HandNet), see REASONING_iter1.md:
  1. The envelope spectrum is normalised with a ROBUST noise-floor estimate
     (median and MAD over the 5-600 Hz grid) instead of LayerNorm (mean/std).
     A fault spectrum is a set of sparse discrete lines; with LayerNorm those
     very lines (1x, 2x, BPFI and its sidebands) inflate the std, so the more
     developed the inner-race fault, the LOWER its own z-score (v1 missed IR 14
     and 21 mils for this reason).  Median/MAD ignore a sparse set of lines.
  2. A "resonance excitation" gate.  Every defect hit (race or ball) is an
     impulse that rings the bearing/housing structural resonances, which for a
     small deep-groove bearing in its housing lie in the 1-6 kHz range.  A
     healthy bearing has no impacts, so the PSD above 1 kHz is a smooth
     broadband floor.  The gate compares the mean PSD in 1-6 kHz with the mean
     PSD in 6-10 kHz (a band too high to be rung strongly but still above the
     anti-alias region).
  3. Ball faults have weak / smeared spectral lines (the ball spins, enters and
     leaves the load zone, and its contact point wanders), so the network
     declares B when the resonance is excited but no race line explains it:
     B gets a baseline 2*TAU once the gate is open, and a race class must beat
     that baseline with its own line.
All fault frequencies come from t2w_base.fault_orders() via t2w_base.templates().
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import HandNet, BANDS, TAU, fault_orders, templates  # noqa: F401

# --- constants with their physical justification ---------------------------
# 1.4826 converts a median absolute deviation into a standard deviation for a
# Gaussian floor (1/Phi^-1(3/4)), so robust z-scores are on the same scale as
# the TAU = 3 threshold chosen a priori in v1.
MAD_TO_STD = 1.4826
# Resonance band = the v1 filter-bank bands that cover 1-6 kHz; reference band
# = 6-10 kHz.  Chosen from where impact-excited housing resonances of a
# 52 mm-OD bearing sit (low kHz) versus where they do not.
RES_BANDS = [k for k, (lo, hi) in enumerate(BANDS) if lo >= 1000 and hi <= 6000]
REF_BANDS = [k for k, (lo, hi) in enumerate(BANDS) if lo >= 6000 and hi <= 10000]
# Gate ramp in dB of PSD excess (resonance over reference).  A flat floor gives
# 0 dB.  6 dB (amplitude x2) is the smallest excess we call "excited"; 12 dB
# (amplitude x4, power x16) is unambiguous impact excitation.  The ramp is
# linear between them.
GATE_LO_DB = 6.0
GATE_HI_DB = 12.0
# Once impacts are proven, a race fault must show its own line clearly above
# the detection threshold to be preferred to the "unexplained impacts = ball"
# hypothesis: we demand twice the a-priori line threshold.
B_BASELINE = 2.0 * TAU
EPS = 1e-12  # numerical floor for the log, far below any sensor noise


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        # Reuse v1's physics layers (filter bank, rectification, envelope,
        # Fourier projections, bin gathering, harmonic templates).  Their
        # weights come from formulas and fault_orders(); nothing is copied
        # from data.
        self.base = HandNet(rpm)
        K = len(BANDS)
        # Bandwidth weights to average PSD over the resonance bands.  The v1
        # band-pass filters have unit energy, so the mean-square output of band
        # k equals the MEAN PSD in that band; the PSD over the union of bands is
        # the bandwidth-weighted average of those means.
        bw = np.array([hi - lo for lo, hi in BANDS], dtype=float)
        wres = np.zeros(K)
        wres[RES_BANDS] = bw[RES_BANDS] / bw[RES_BANDS].sum()
        wref = np.zeros(K)
        wref[REF_BANDS] = bw[REF_BANDS] / bw[REF_BANDS].sum()
        self.psd = nn.Linear(K, 2, bias=False)
        with torch.no_grad():
            self.psd.weight.copy_(torch.tensor(np.stack([wres, wref]), dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_parts=False):
        b = self.base
        y = torch.relu(b.fb(x))
        r = b.absum(y)                                   # |band signal|, (B, K, T)
        e = b.pool(r)                                    # envelope, (B, K, L)

        # ---- gate: PSD excess of the resonance band over the reference band
        ms = (r ** 2).mean(dim=2)                        # mean PSD per band (unit-energy filters)
        pr = self.psd(ms)                                # (B, 2): [res, ref]
        excess_db = 10.0 * torch.log10((pr[:, 0] + EPS) / (pr[:, 1] + EPS))
        gate = torch.clamp((excess_db - GATE_LO_DB) / (GATE_HI_DB - GATE_LO_DB), 0.0, 1.0)

        # ---- envelope spectrum, as v1
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, 8, 8).view(B, K, b.F)   # NPH = 8 phases
        # ---- robust z-score: floor = median, spread = 1.4826 * MAD
        med = m.median(dim=2, keepdim=True).values
        mad = (m - med).abs().median(dim=2, keepdim=True).values
        zs = (m - med) / (MAD_TO_STD * mad + EPS)

        g = b.gather(zs).view(B * K, 1, -1)
        g = b.slotmax(g).view(B, K, b.nh)
        sc = b.harm(g).max(dim=1).values                 # (B, 3): IR, B, OR line scores

        # ---- logits
        # Normal: a-priori threshold TAU, withdrawn as the resonance is excited.
        ln = TAU * (1.0 - gate)
        # IR / OR: their own harmonic line score (as v1).
        lir = sc[:, 0]
        lor = sc[:, 2]
        # B: before the gate opens, its own line score (v1 behaviour).  Once the
        # gate is open the B line score is NOT used: with a 0.5 s window the
        # envelope resolution is 2 Hz (Hann main lobe ~4 Hz), and the ball-spin
        # lines collide with shaft-modulation sidebands of an inner-race fault
        # (BSF = 2.357x vs BPFI - 3x = 2.415x: 0.058x = 1.7 Hz at 1750 rpm,
        # inside the +-(1%+1 Hz) slot).  An IR fault, whose impacts are
        # amplitude-modulated at 1x as the defect turns through the load zone,
        # therefore lights the "BSF" slot too.  B is decided by exclusion:
        # impacts proven, no race line above 2*TAU.
        lb = sc[:, 1] * (1.0 - gate) + B_BASELINE * gate
        out = torch.stack([ln, lir, lb, lor], dim=1)
        if return_parts:
            return out, sc, excess_db, gate
        return out
