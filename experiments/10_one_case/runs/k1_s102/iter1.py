"""iter1: v1 (HandNet) + a "non-periodic bearing-defect energy" path for ball faults.

Physics of the change (see REASONING_iter1.md):
  * v1 decides with envelope-spectrum lines (z-scores). A rolling element spins about a
    wandering axis and slips, so a ball defect touches the races irregularly: its impacts
    excite the structural resonances (> 1 kHz) but give no stable line comb. v1 therefore
    sees only noise-level lines on a ball fault (here the best line, BPFO = Nb*FTF, scored
    3.01, which is exactly the noise ceiling of v1's z-statistic on a line-free spectrum).
  * New path: energy above the 1 kHz split (structural resonances excited by impacts)
    against energy below it (rotor dynamics: shaft harmonics, ~30x shaft < 1 kHz). It is a
    dimensionless ratio inside the same window, so sensor gain and machine size cancel.
    When it is an order of magnitude (10 dB) or more, a bearing defect is injecting energy.
  * That evidence is given to B with a logit just above v1's noise ceiling: it wins over
    noise-level IR/OR scores (no periodic signature = the ball case) but loses against
    any real IR/OR line comb, so v1's IR and OR decisions are kept whenever v1 had real
    periodic evidence for them.
Fault frequencies are only used inside HandNet, which takes them from fault_orders().
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, FS, TAPS, TAU, BANDS, templates, fault_orders  # noqa: F401 (fault_orders feeds templates())

# Split between rotor dynamics and structural resonances. It equals the lowest edge of v1's
# analysis bands (BANDS[0][0] = 1 kHz): below it live the shaft harmonics (30x of a
# 1800 rpm shaft is 900 Hz), above it the resonances that impacts excite.
F_SPLIT = float(BANDS[0][0])

# Threshold on 10*log10(E_hf / E_lf): 10 dB = high-frequency energy one order of magnitude
# above rotor-dynamic energy. In a healthy bearing the rolling noise is of the same order
# as the rotor vibration (0-5 dB); only repeated impacts on a defect push it an order of
# magnitude higher. Ramp of +-1 dB (half a factor of ~1.6 in energy) to avoid a hard step.
R_ON_DB = 10.0
R_RAMP_DB = 2.0

# --- Noise statistics of v1's line scores (white-noise envelope, no lines) ---------------
# Envelope-spectrum magnitudes of noise are Rayleigh(sigma): mean 1.2533 sigma, std 0.6551
# sigma, so after v1's z-scoring a single cell has mean 0, std 1. A v1 "slot" is the max
# over a +-(1% f0 + 1 Hz) window = 4-6 Hz, i.e. 2-3 independent cells of the 0.5 s window
# (2 Hz resolution). Rayleigh order statistics: E[max of 2] = 1.620 sigma -> z 0.56,
# E[max of 3] = 1.825 sigma -> z 0.87; take the middle, and the max of 2-3 cells shrinks
# the spread from 1 to ~0.8.
MU_SLOT = 0.75
SIG_SLOT = 0.8
# A class score is a weighted mean of slots: noise std SIG_SLOT*sqrt(sum w^2)/sum w
# (weights from templates(), so it follows the geometry). Its noise ceiling is put at
# Z_CEIL std: one-sided Gaussian tail 2.3e-4 per band, ~1e-3 per window over 5 bands.
Z_CEIL = 3.5
# The ball fallback logit sits above Normal (TAU) by ~one per-band noise std of a class
# score (0.42-0.57 for the IR/B/OR templates), so it wins only with a clear excess energy.
B_MARGIN = 0.5
B_FALLBACK = TAU + B_MARGIN
# Each unit by which an IR or OR score exceeds its own noise ceiling is real periodic
# evidence and removes one unit from the non-periodic (ball) hypothesis (symmetric trade).
K_EXPLAIN = 1.0


def lowpass_unit_dc(fc, n=TAPS):
    """Windowed-sinc low-pass, normalised to unit gain at DC (so energies are physical)."""
    t = np.arange(n) - (n - 1) / 2
    h = 2 * fc / FS * np.sinc(2 * fc / FS * t) * np.hamming(n)
    return h / h.sum()


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = HandNet(rpm)                       # unchanged physics-written envelope net
        self.lp = nn.Conv1d(1, 1, TAPS, bias=False)  # rotor-dynamics band (< F_SPLIT)
        h = lowpass_unit_dc(F_SPLIT)[::-1].copy()    # conv1d is correlation (symmetric anyway)
        with torch.no_grad():
            self.lp.weight.copy_(torch.tensor(h, dtype=torch.float32).view(1, 1, TAPS))
        self.crop = (TAPS - 1) // 2                  # group delay of the linear-phase FIR
        # noise ceilings of the IR and OR scores (see constants above)
        tpl = templates()
        ceil = []
        for c in ("IR", "OR"):
            w = np.array([wt for _, wt in tpl[c]])
            sig_eff = SIG_SLOT * math.sqrt((w ** 2).sum()) / w.sum()
            ceil.append(MU_SLOT + Z_CEIL * sig_eff)
        self.register_buffer("ceil_iro", torch.tensor(ceil, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def hf_lf_db(self, x):
        x = x - x.mean(dim=-1, keepdim=True)         # accelerometer DC offset is not vibration
        lf = self.lp(x)                              # (B,1,L)
        L = lf.shape[-1]
        hf = x[..., self.crop:self.crop + L] - lf    # complementary high-pass (> F_SPLIT)
        e_lf = (lf ** 2).mean(dim=(1, 2))
        e_hf = (hf ** 2).mean(dim=(1, 2))
        eps = 1e-12                                  # numerical floor only
        return 10.0 * torch.log10((e_hf + eps) / (e_lf + eps))

    def forward(self, x, return_scores=False):
        logits, sc = self.v1(x, return_scores=True)  # [Normal=TAU, IR, B, OR]
        r_db = self.hf_lf_db(x)
        g = torch.clamp((r_db - (R_ON_DB - R_RAMP_DB / 2)) / R_RAMP_DB, 0.0, 1.0)
        b_fb = B_FALLBACK * g                        # 0 when no excess HF energy
        excess = torch.relu(sc[:, [0, 2]] - self.ceil_iro).max(dim=1).values   # IR, OR
        b_fb = torch.relu(b_fb - K_EXPLAIN * excess)  # periodic evidence explains the energy
        out = logits.clone()
        out[:, 2] = torch.maximum(logits[:, 2], b_fb)
        if return_scores:
            return out, sc, r_db
        return out
