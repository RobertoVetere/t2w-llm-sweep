"""iter2: iter1 (v1 + non-periodic HF-energy ball path) + a resonance-shape check and a
speed-aware rotor/structure split. Both changes are physical safeguards for moving the
network to other machines; neither changes v1's IR/OR physics.

Physics of the changes (see REASONING_iter2.md):
  1. Resonance check. A defect impact is a short force pulse that rings the structure's
     resonances, so its high-frequency energy is CONCENTRATED in the band holding the
     dominant resonance. Electronic / sensor noise is white: equal power density in every
     band. iter1 gated only on E(>split)/E(<split), which white noise alone pushes to
     ~13.6 dB (> the 10 dB gate) -> a noisy sensor would have been called "ball fault".
     Now the ball path also needs the densest of v1's bands to hold at least twice
     (3 dB) the mean high-frequency density.
  2. Speed-aware split. The rotor-dynamic content (shaft harmonics, looseness, vane/gear
     passes) extends to ~30x shaft speed, which scales with speed; the structural
     resonances do not. The split is max(1 kHz, 30x shaft), so on a fast machine shaft
     harmonics are not counted as "impact energy". At 1730-1797 rpm it is 1 kHz (= iter1).
Fault frequencies are only used inside HandNet (templates() <- fault_orders()).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import HandNet, FS, TAPS, TAU, BANDS, templates, fault_orders  # noqa: F401 (fault_orders feeds templates())

# --- rotor / structure split -----------------------------------------------------------
# Lowest edge of v1's analysis bands (1 kHz) is where v1 starts looking for impacts.
# Rotor-dynamic vibration (1x..~30x shaft: unbalance, misalignment, looseness harmonics,
# vane/blade/gear passes) must stay below the split, so the split also follows 30x shaft.
F_SPLIT_MIN = float(BANDS[0][0])
N_ROTOR_HARM = 30.0

# --- HF/LF gate (unchanged from iter1) ---------------------------------------------------
# 10 dB = high-frequency energy one order of magnitude above rotor-dynamic energy; a
# healthy bearing's rolling noise is of the same order as rotor vibration (0-5 dB).
# Ramp of 2 dB to avoid a hard step.
R_ON_DB = 10.0
R_RAMP_DB = 2.0

# --- resonance-concentration gate (new) ---------------------------------------------------
# Concentration C = (power density of the densest v1 band) / (mean density over 1-22 kHz).
# White noise: C = 1 (0 dB) by definition. An impact-excited resonance puts most energy in
# one band: C >= 2 (3 dB, energy density doubled) means the HF spectrum is shaped by a
# mechanical resonance, not flat. Ramp 2-4 dB (+-1 dB around 3 dB, same width as above).
C_ON_DB = 3.0
C_RAMP_DB = 2.0

# --- noise statistics of v1's line scores (unchanged from iter1) ---------------------------
# Rayleigh order statistics of a slot = max of 2-3 independent 2 Hz cells of a z-scored
# envelope spectrum: mean ~0.75, std ~0.8.
MU_SLOT = 0.75
SIG_SLOT = 0.8
# Ceiling at 3.5 std of a weighted slot mean (one-sided tail 2.3e-4 per band).
Z_CEIL = 3.5
# Ball fallback logit: one per-band noise std (~0.5) above Normal (TAU).
B_MARGIN = 0.5
B_FALLBACK = TAU + B_MARGIN
# Each unit of IR/OR score above its noise ceiling removes one unit of ball fallback.
K_EXPLAIN = 1.0


def lowpass_unit_dc(fc, n=TAPS):
    """Windowed-sinc low-pass, normalised to unit gain at DC (so energies are physical)."""
    t = np.arange(n) - (n - 1) / 2
    h = 2 * fc / FS * np.sinc(2 * fc / FS * t) * np.hamming(n)
    return h / h.sum()


def ramp(v, on, width):
    return torch.clamp((v - (on - width / 2)) / width, 0.0, 1.0)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = HandNet(rpm)                       # unchanged physics-written envelope net
        fr = rpm / 60.0
        self.f_split = max(F_SPLIT_MIN, N_ROTOR_HARM * fr)
        self.lp = nn.Conv1d(1, 1, TAPS, bias=False)  # rotor-dynamics band (< f_split)
        h = lowpass_unit_dc(self.f_split)[::-1].copy()
        with torch.no_grad():
            self.lp.weight.copy_(torch.tensor(h, dtype=torch.float32).view(1, 1, TAPS))
        self.crop = (TAPS - 1) // 2                  # group delay of the linear-phase FIR
        # Band widths of v1's filters: v1's band-pass kernels have unit energy, so the
        # output power of band k is its mean power density (equal across bands for white
        # noise). Mean HF density = bandwidth-weighted mean of the band densities.
        bw = np.array([hi - lo for lo, hi in BANDS], dtype=np.float64)
        self.register_buffer("bw_frac", torch.tensor(bw / bw.sum(), dtype=torch.float32))
        # noise ceilings of the IR and OR scores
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
        lf = self.lp(x)
        L = lf.shape[-1]
        hf = x[..., self.crop:self.crop + L] - lf    # complementary high-pass (> f_split)
        eps = 1e-12                                  # numerical floor only
        return 10.0 * torch.log10(((hf ** 2).mean(dim=(1, 2)) + eps) / ((lf ** 2).mean(dim=(1, 2)) + eps))

    def conc_db(self, x):
        yb = self.v1.fb(x)[:, 0::2]                  # +h_k channels of v1's filter bank
        p = (yb ** 2).mean(dim=-1)                   # (B, K) band power densities
        mean_d = (p * self.bw_frac).sum(dim=1)
        eps = 1e-12
        return 10.0 * torch.log10((p.max(dim=1).values + eps) / (mean_d + eps))

    def forward(self, x, return_scores=False):
        logits, sc = self.v1(x, return_scores=True)  # [Normal=TAU, IR, B, OR]
        x0 = x - x.mean(dim=-1, keepdim=True)        # accelerometer DC offset is not vibration
        r_db = self.hf_lf_db(x0)
        c_db = self.conc_db(x0)
        g = ramp(r_db, R_ON_DB, R_RAMP_DB) * ramp(c_db, C_ON_DB, C_RAMP_DB)
        b_fb = B_FALLBACK * g
        excess = torch.relu(sc[:, [0, 2]] - self.ceil_iro).max(dim=1).values   # IR, OR
        b_fb = torch.relu(b_fb - K_EXPLAIN * excess)  # periodic evidence explains the energy
        out = logits.clone()
        out[:, 2] = torch.maximum(logits[:, 2], b_fb)
        if return_scores:
            return out, sc, r_db, c_db
        return out
