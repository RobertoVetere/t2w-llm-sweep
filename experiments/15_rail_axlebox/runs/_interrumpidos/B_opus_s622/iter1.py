"""Network v2 (iteration 1) for the railway axlebox bearing.  Input x: (B, 1, 192000) at 48 kHz, output logits (B, 4)
in the order Normal, IR, B, OR.  Every number below is either taken from the bearing geometry
(t2w_base.fault_orders()) or set from a stated physical argument.  Nothing is fitted to data.

Pipeline (all fixed linear operators + modulus / max / median, no learned weights):
  1. DFT of the whole 4 s window and a bank of octave-wide, half-octave-spaced band-pass masks applied to the
     positive frequencies only  ->  analytic signal of each band  ->  modulus = Hilbert envelope.
  2. Hann-windowed DFT of each envelope (resolution 1/T = 0.25 Hz, coherent over the whole 4 s window).
  3. Normalisation of each band's envelope spectrum by its median (robust noise floor) -> "ratio to floor".
  4. For every fault line (order taken from fault_orders()), max of the ratio inside a slip tolerance window.
  5. Weighted harmonic sums per family (IR, B, OR) and max over bands.
  6. Modulation rule: a cage-rate (FTF) line in the envelope of a resonance band means the defect travels with the
     cage, i.e. it is on a rolling element; then the fault evidence is attributed to B, not to the races.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
NWIN = 192000                   # 4 s window
T_WIN = NWIN / FS               # 4 s -> envelope spectrum resolution 1/T = 0.25 Hz

# Resonance bands.  Lowest edge 2 kHz: below it the housing signal is dominated by wheel/rail and bogie structural
# vibration and by the rattling of the (healthy) cage and rollers, which is not impulsive fault excitation (in the
# healthy windows of this axlebox the 1-2 kHz envelope even carries a cage-rate line).  Bands are one octave wide
# (a housing resonance plus its damping skirt fits inside one octave, and an octave starting at 2 kHz is 2 kHz wide,
# i.e. twice the highest envelope line we use at 2000 rpm, so the envelope keeps all fault harmonics), and they are
# stepped by half an octave so that every resonance lies completely inside at least one band.  Upper limit 22 kHz:
# below the 24 kHz Nyquist frequency.
F_LO, F_HI = 2000.0, 22000.0
BANDS = []
_f = F_LO
while _f * 2 <= F_HI * 1.0001:
    BANDS.append((_f, _f * 2))
    _f *= math.sqrt(2)
BANDS.append((F_HI / 2, F_HI))          # last octave, closes the range up to 22 kHz
TAPER = 0.1                             # each band edge is a raised-cosine ramp of 10 % of the band width, to avoid
                                        # long ringing of a brick-wall filter (ringing would smear impacts in time)

SLIP = 0.015                            # rolling elements and cage slip 1-2 % in a loaded roller bearing; the race
                                        # orders move with the cage speed too, so 1.5 % relative tolerance for all
BIN = 1.0 / T_WIN                       # + one resolution bin (0.25 Hz) for the Hann main lobe / bin quantisation

# Detection threshold, in units of "envelope spectrum magnitude / median of the band's envelope spectrum".
# For pure noise the envelope spectrum magnitude is Rayleigh distributed; median = 1.1774 sigma, so
# P(bin > r * median) = exp(-(1.1774 r)^2 / 2).  A single noise bin exceeds 4x the median with probability 1.5e-5,
# and a weighted average of several harmonics (each the max of ~3-6 bins, noise mean ~2) reaches 4 only if the
# harmonics are coherently present.  TAU = 4 therefore keeps the false-alarm rate per window well below 1e-3 for
# the ~6 bands x 3 families tested.
TAU = 4.0

# Cage-modulation gate.  Same Rayleigh argument for the single FTF line: below 4x the floor it is noise (gate 0);
# at 6x the floor (P_noise ~ 1e-9 per bin) it is certainly a cage-rate modulation of the impacts (gate 1).
GATE_LO, GATE_HI = 4.0, 6.0


def templates():
    """Fault lines per family: (order, weight).  Weights: fundamental and its first harmonic 1.0 (the most
    reliable lines of an impulse train), modulation sidebands 0.5 (they carry half of the modulation energy each)."""
    o = fault_orders()
    bpfo, bpfi, bsf, ftf = o["bpfo"], o["bpfi"], o["bsf"], o["ftf"]
    return {
        # inner race: defect rotates with the shaft -> impulses at BPFI, amplitude-modulated at 1x (load zone)
        "IR": [(bpfi, 1.0), (2 * bpfi, 1.0), (bpfi - 1.0, 0.5), (bpfi + 1.0, 0.5)],
        # rolling element: defect hits both races once per roller spin -> 2xBSF, modulated by the cage (FTF)
        "B": [(2 * bsf, 1.0), (4 * bsf, 1.0), (2 * bsf - ftf, 0.5), (2 * bsf + ftf, 0.5), (bsf, 0.5)],
        # outer race: defect fixed in the load zone -> pure BPFO train, no modulation
        "OR": [(bpfo, 1.0), (2 * bpfo, 1.0), (3 * bpfo, 0.5)],
        # cage-rate line in the envelope: the modulation signature of a defect that travels with the cage
        "CAGE": [(ftf, 1.0)],
    }


def band_mask(lo, hi, nfreq):
    f = np.arange(nfreq) * FS / NWIN
    m = np.zeros(nfreq)
    w = TAPER * (hi - lo)
    inside = (f >= lo + w) & (f <= hi - w)
    m[inside] = 1.0
    up = (f > lo) & (f < lo + w)
    m[up] = 0.5 - 0.5 * np.cos(np.pi * (f[up] - lo) / w)
    dn = (f > hi - w) & (f < hi)
    m[dn] = 0.5 - 0.5 * np.cos(np.pi * (hi - f[dn]) / w)
    return m


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        nfreq = NWIN // 2 + 1
        # 1) band masks on the one-sided spectrum, x2 = analytic signal (Hilbert transform built into the mask)
        masks = np.stack([2.0 * band_mask(lo, hi, nfreq) for lo, hi in BANDS])
        self.register_buffer("masks", torch.tensor(masks, dtype=torch.float32))
        # 2) Hann window for the envelope spectrum (sidelobes -31 dB, so the strong 1x / wheel lines do not leak
        #    into neighbouring fault lines)
        hann = np.hanning(NWIN)
        self.register_buffer("hann", torch.tensor(hann / hann.sum(), dtype=torch.float32))
        fe = np.arange(nfreq) / T_WIN
        tpl = templates()
        allorders = [o for c in tpl for o, _ in tpl[c]]
        # 3) floor reference: envelope spectrum between half the lowest line and 1.2x the highest line (the region
        #    where fault lines live; the median there is the local noise floor, insensitive to a few peaks)
        flo, fhi = 0.5 * min(allorders) * fr, 1.2 * max(allorders) * fr
        ref = np.where((fe >= flo) & (fe <= fhi))[0]
        self.register_buffer("ref", torch.tensor(ref, dtype=torch.long))
        # 4) slot indices: every line gets the bins within its slip tolerance, padded by repetition
        self.fam = ["IR", "B", "OR", "CAGE"]
        idx, owner, wts = [], [], []
        for c, name in enumerate(self.fam):
            for order, w in tpl[name]:
                f0 = order * fr
                tol = SLIP * f0 + BIN
                ii = np.where(np.abs(fe - f0) <= tol)[0]
                idx.append(ii); owner.append(c); wts.append(w)
        S = max(len(i) for i in idx)
        G = np.stack([np.concatenate([i, np.repeat(i[-1:], S - len(i))]) for i in idx])
        self.register_buffer("slots", torch.tensor(G, dtype=torch.long))
        # 5) harmonic weighting: normalised weighted mean per family
        H = np.zeros((len(self.fam), len(idx)))
        for s, (c, w) in enumerate(zip(owner, wts)):
            H[c, s] = w
        H /= H.sum(1, keepdims=True)
        self.register_buffer("H", torch.tensor(H, dtype=torch.float32))
        self.nmax = int(fhi * T_WIN) + 2 + S      # highest envelope bin we need

    def scores(self, x):
        B = x.shape[0]
        X = torch.fft.rfft(x[:, 0, :NWIN].double(), dim=-1)                  # (B, F)
        Z = X[:, None, :] * self.masks[None].double()                        # (B, K, F) one-sided, x2
        z = torch.fft.ifft(Z, n=NWIN, dim=-1)                                 # analytic signal of each band
        e = z.abs()                                                           # Hilbert envelope
        h = self.hann.double()
        e = e - (e * h).sum(-1, keepdim=True)                                 # remove Hann-weighted DC exactly
        A = torch.fft.rfft(e * h, dim=-1)[..., :self.nmax].abs()             # envelope spectrum (B, K, nmax)
        floor = A[..., self.ref].median(dim=-1, keepdim=True).values
        R = A / floor                                                         # ratio to noise floor
        lines = R[..., self.slots].max(dim=-1).values                         # (B, K, n_lines)
        fam = lines @ self.H.double().T                                       # (B, K, 4) weighted family means
        return fam.max(dim=1).values.float()                                  # best band per family

    def forward(self, x):
        s = self.scores(x)
        s_ir, s_b, s_or, cage = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        # modulation rule: gate g in [0,1] rises linearly from GATE_LO to GATE_HI times the floor.  An outer-race
        # defect is fixed in the load zone and an inner-race defect turns with the shaft: neither produces a
        # cage-rate modulation of the impacts.  When g = 1 the impacts come from a rolling element, whatever line
        # family they fall on (for this bearing 2xBSF + 2xFTF lies within 0.7 % of BPFO, so the carrier alone cannot
        # tell a roller from the outer race; the modulation can).
        g = ((cage - GATE_LO) / (GATE_HI - GATE_LO)).clamp(0.0, 1.0)
        race = torch.maximum(s_ir, s_or)
        logit_b = torch.maximum(s_b, g * race)
        logit_ir = (1 - g) * s_ir
        logit_or = (1 - g) * s_or
        logit_n = torch.full_like(s_b, TAU)                                   # Normal: constant detection threshold
        return torch.stack([logit_n, logit_ir, logit_b, logit_or], dim=1)
