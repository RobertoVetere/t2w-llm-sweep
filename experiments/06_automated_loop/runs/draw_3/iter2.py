"""iter2: hand-written bearing diagnosis network, revised by reasoning (no fitting).

Same physics as iter1 (robust envelope spectrum, resonance-excitation gate,
ball fault by exclusion).  One change, see REASONING_iter2.md:

  The "healthy" threshold used while the resonance gate is closed was the
  a-priori TAU = 3 inherited from v1.  But the network does not test ONE bin:
  each race/ball score is built from the maxima of many envelope-spectrum bins
  (every slot around every fault harmonic, in every one of the five bands).
  On a healthy machine those bins are noise, and the largest of ~100 noise
  bins routinely exceeds z = 3 (healthy windows already reach 2.8 here).
  iter2 replaces TAU by a detection threshold Z_DET computed at construction
  from the statistics of the noise floor (Rayleigh magnitude, robust z-scale)
  and a target false-alarm probability per window, with the number of
  independent looks counted from the actual slot layout.  The slot layout
  depends on fault_orders() and rpm, so Z_DET follows the geometry and speed
  of whatever machine the network is moved to.

All fault frequencies come from t2w_base.fault_orders() via t2w_base.templates()
(through HandNet's slot construction).
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import HandNet, BANDS, TAU, FENV, fault_orders, templates  # noqa: F401

# --- constants with their physical justification ---------------------------
# 1.4826 converts a median absolute deviation into a standard deviation for a
# Gaussian floor (1/Phi^-1(3/4)); the robust z-score of iter1 is kept.
MAD_TO_STD = 1.4826
# Resonance / reference bands for the impact gate (unchanged from iter1):
# impact-excited housing resonances of a small deep-groove bearing sit in the
# low kHz (1-6 kHz); 6-10 kHz is a band they do not ring strongly.
RES_BANDS = [k for k, (lo, hi) in enumerate(BANDS) if lo >= 1000 and hi <= 6000]
REF_BANDS = [k for k, (lo, hi) in enumerate(BANDS) if lo >= 6000 and hi <= 10000]
# Gate ramp in dB of PSD excess: 0 dB = flat floor; 6 dB = amplitude x2
# (smallest excess we call excited); 12 dB = power x16 (unambiguous).
GATE_LO_DB = 6.0
GATE_HI_DB = 12.0
# Once impacts are proven, a race fault must show its own line clearly: twice
# the a-priori line threshold (unchanged from iter1).  It must also stay above
# Z_DET (asserted in the constructor) so that a race line that would not even
# be detected on a quiet machine can never beat the ball hypothesis.
B_BASELINE = 2.0 * TAU
# Target probability that a HEALTHY window raises any fault alarm.  1e-3 per
# 0.5 s window is a usual monitoring requirement (a handful of false alarms
# per hour of continuous data, removed by any 2-out-of-3 confirmation logic),
# and keeps v1's "no false alarms" property with a stated margin.
PFA_WINDOW = 1e-3
EPS = 1e-12  # numerical floor for the log, far below any sensor noise


def rayleigh_robust_z(p_exceed):
    """Robust z-score (median / 1.4826*MAD scale) of the Rayleigh quantile
    exceeded with probability p_exceed.

    Physical basis: away from discrete lines, each envelope-spectrum bin is a
    Fourier coefficient of a long noisy record, i.e. by the central limit
    theorem a circular complex Gaussian, so its magnitude is Rayleigh.  Unit
    scale is used because the robust z is scale free.
      CDF F(r) = 1 - exp(-r^2/2); median = sqrt(2 ln 2);
      MAD = a such that F(med+a) - F(med-a) = 1/2 (no closed form: bisection
      on a known monotone function of a, no data involved).
    """
    F = lambda r: 1.0 - math.exp(-0.5 * max(r, 0.0) ** 2)
    med = math.sqrt(2.0 * math.log(2.0))
    lo, hi = 0.0, 5.0
    for _ in range(100):
        a = 0.5 * (lo + hi)
        if F(med + a) - F(med - a) < 0.5:
            lo = a
        else:
            hi = a
    mad = 0.5 * (lo + hi)
    r = math.sqrt(-2.0 * math.log(p_exceed))
    return (r - med) / (MAD_TO_STD * mad)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        # Reuse v1's physics layers (filter bank, rectification, envelope,
        # Fourier projections, bin gathering, harmonic templates built from
        # fault_orders()).  Nothing is copied from data.
        self.base = HandNet(rpm)
        b = self.base
        K = len(BANDS)
        # Bandwidth weights to average PSD over the resonance / reference
        # bands (unit-energy filters: mean-square output = mean PSD).
        bw = np.array([hi - lo for lo, hi in BANDS], dtype=float)
        wres = np.zeros(K)
        wres[RES_BANDS] = bw[RES_BANDS] / bw[RES_BANDS].sum()
        wref = np.zeros(K)
        wref[REF_BANDS] = bw[REF_BANDS] / bw[REF_BANDS].sum()
        self.psd = nn.Linear(K, 2, bias=False)
        with torch.no_grad():
            self.psd.weight.copy_(torch.tensor(np.stack([wres, wref]), dtype=torch.float32))

        # ---- detection threshold from the slot layout -------------------
        # Distinct envelope-grid bins looked at by each slot (the gather
        # matrix pads short slots by repeating a bin, so count distinct ones).
        G = b.gather.weight.detach().numpy()
        bins_per_slot = [int((G[s * b.S:(s + 1) * b.S].sum(0) > 0).sum()) for s in range(b.nh)]
        # The grid is 1 Hz but the envelope record lasts T = L/FENV s, so
        # Fourier values closer than 1/T Hz are not independent: one
        # independent look per 1/T Hz.
        T = b.L / FENV
        grid_step = 1.0  # Hz, t2w_base.FGRID spacing
        looks_per_band = sum(max(1.0, n * grid_step * T) for n in bins_per_slot)
        n_looks = K * looks_per_band
        # A class score is a weighted MEAN of slot maxima, so it can exceed z
        # only if at least one looked-at bin exceeds z: the union bound over
        # all looks of all classes gives a conservative per-look probability.
        p_look = 1.0 - (1.0 - PFA_WINDOW) ** (1.0 / n_looks)
        self.z_det = float(rayleigh_robust_z(p_look))
        self.n_looks = n_looks
        assert self.z_det <= B_BASELINE, "ball baseline must lie above the detection threshold"
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_parts=False):
        b = self.base
        y = torch.relu(b.fb(x))
        r = b.absum(y)                                   # |band signal|, (B, K, T)
        e = b.pool(r)                                    # envelope, (B, K, L)

        # ---- gate: PSD excess of the resonance band over the reference band
        ms = (r ** 2).mean(dim=2)
        pr = self.psd(ms)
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
        # Normal: the noise-statistics detection threshold Z_DET (was TAU),
        # withdrawn as the resonance is excited.
        ln = self.z_det * (1.0 - gate)
        lir = sc[:, 0]
        lor = sc[:, 2]
        # B: own line score while the gate is closed; once impacts are proven,
        # decided by exclusion (BSF = 2.357x collides with the IR sideband
        # BPFI - 3x = 2.415x at 2 Hz resolution, see iter1).
        lb = sc[:, 1] * (1.0 - gate) + B_BASELINE * gate
        out = torch.stack([ln, lir, lb, lor], dim=1)
        if return_parts:
            return out, sc, excess_db, gate
        return out
