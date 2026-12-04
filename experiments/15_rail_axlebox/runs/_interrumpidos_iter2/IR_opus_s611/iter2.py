"""Network iter1 for the railway axlebox bearing (4 s windows, 48 kHz, input (B, 1, 192000), logits Normal/IR/B/OR).

Physics-only design (no fitting). Changes with respect to the deployed v1 (see REASONING_iter1.md):
  * the envelope spectrum is computed over the WHOLE 4 s window (0.25 Hz resolution) instead of eight 0.5 s chunks
    (2 Hz resolution, Hann main lobe +-4 Hz) whose logits were averaged.  At axle speeds of a few hundred rpm the shaft
    frequency is only 3-10 Hz, so 0.5 s chunks cannot separate a fault line from its +-1x sidebands, and each chunk
    contains only a handful of impacts;
  * the spectrum is normalised by its MEDIAN (robust noise floor) instead of mean/std: a fault produces a whole comb of
    lines (harmonics and sidebands) that inflates the standard deviation and hid the fault in v1;
  * every component of a fault family is scored as log(peak / floor), and the family score is the weighted mean of
    these log ratios; a fault line has to be clearly above the Rayleigh noise floor;
  * the search window around each fault line is relative (slip) plus a resolution term and never extends to an integer
    shaft harmonic (a comb at k x shaft comes from wheel/axle/unbalance, not from the bearing);
  * the IR family includes the +-1x shaft sidebands (the defect rotates with the shaft through the load zone), the B
    family the +-FTF sidebands (the roller rotates with the cage), the OR family has no sidebands (fixed defect).
All fault frequencies come from t2w_base.fault_orders(), so the geometry and the speed can change.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders, bandpass, FS, TAPS

WIN = 192000                       # 4 s at 48 kHz
POOL = 16                          # envelope sampled at 48000/16 = 3000 Hz -> Nyquist 1500 Hz, enough for
FENV = FS / POOL                   # 3 x BPFI at 2000 rpm for bearings up to ~17 rollers (8.8 x 33.3 Hz x 3 = 880 Hz)
# Demodulation bands: resonances excited by the impacts lie in the kHz range; the band with the clearest
# periodicity is chosen afterwards by a max over bands (the fault is not known to excite a particular resonance).
BANDS = [(1000, 3000), (2000, 5000), (5000, 10000), (10000, 16000), (16000, 22000), (2000, 15000)]
SLIP = 0.015                       # rolling bearings slip 1-2 % (cage lags the kinematic speed): relative tolerance
# Fault threshold.  Each line is scored as log(peak / x_m), x_m = expected noise maximum of its window (see below),
# so noise-only lines score ~0.  For a Rayleigh noise bin P(R > x * median) = 2**(-x**2); with a typical window of
# m_eff ~ 4-8 independent bins (x_m ~ 1.6) a line 2.5 x above x_m (x = 4) occurs by chance with probability
# m * 2**(-16) ~ 1e-4.  The family score is a weighted mean of several lines, so a chance crossing is rarer still.
T_FAULT = 2.5


def _templates(o):
    """(class, [(order of shaft speed, weight)]): the physically expected lines of each defect.
    Fundamental weight 1; harmonics and modulation sidebands 0.5 (they are expected but weaker / not always present)."""
    return {
        # inner race: defect rotates with the shaft -> BPFI, 2xBPFI, and amplitude modulation by the load zone at 1x
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # rolling element: the defect hits both races -> 2xBSF dominant, BSF, 4xBSF, and cage (FTF) modulation
        "B": [(2 * o["bsf"], 1.0), (o["bsf"], 0.5), (4 * o["bsf"], 0.5),
              (2 * o["bsf"] - o["ftf"], 0.5), (2 * o["bsf"] + o["ftf"], 0.5)],
        # outer race: defect fixed in the load zone -> pure BPFO comb, no modulation
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.7), (3 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        self.fr = fr
        K = len(BANDS)
        self.K = K
        # 1) band-pass filter bank (same windowed-sinc design as v1), followed by |.| = full-wave rectification
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            w[k, 0] = bandpass(lo, min(hi, 0.47 * FS))[::-1]     # conv1d is a correlation
        self.fb = nn.Conv1d(1, K, TAPS, bias=False, padding=TAPS // 2)
        # 2) low-pass + decimation of the rectified signal -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = WIN // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                                   # spectral bin = 1 / 4 s = 0.25 Hz
        nbin = L // 2 + 1
        fgrid = np.arange(nbin) * df
        # 3) windows around each expected line
        o = fault_orders()
        tpl = _templates(o)
        fmax_ok = 0.9 * FENV / 2                        # keep lines clear of the envelope Nyquist (AvgPool roll-off)
        idx_list, comp_w = [], []
        self.classes = ["IR", "B", "OR"]
        fam_slices = []
        self.info = []

        def half_width(f0):
            # slip (relative) + 1.5 bins (Hann main lobe is +-2 bins, the peak may sit between bins)
            return SLIP * f0 + 1.5 * df

        # Extended comb of every family (lines a defect of that family can produce, in orders of shaft speed).
        # Used to drop "ambiguous" template lines: a line that another family (or a plain shaft-harmonic comb from
        # wheel/axle/unbalance) also produces at a frequency we cannot resolve from it carries no evidence for the
        # family it belongs to.  This is pure geometry: it is recomputed for any bearing and speed.
        comb = {
            "IR": [k * o["bpfi"] + m for k in (1, 2, 3) for m in (-3, -2, -1, 0, 1, 2, 3)],
            "B": [k * o["bsf"] + m * o["ftf"] for k in (1, 2, 3, 4, 6) for m in (-1, 0, 1)],
            "OR": [k * o["bpfo"] for k in (1, 2, 3, 4)],
        }
        for c in self.classes:
            start = len(idx_list)
            for j, (order, wt) in enumerate(tpl[c]):
                f0 = order * fr
                if f0 <= 2 * df or f0 >= fmax_ok:       # line not resolvable / not representable: drop it
                    continue
                tol = half_width(f0)
                # never reach an integer shaft harmonic: a k x fr comb is a wheel/axle signature, not this defect.
                dist = abs(order - round(order)) * fr
                ambiguous = dist - tol < 2.0 * df                # window reaches the main lobe of a k x fr line
                if j > 0:
                    # secondary lines: never reach an integer shaft harmonic (a k x fr comb is a wheel/axle/unbalance
                    # signature, not this defect); stop 2 bins (Hann main lobe) before k x fr.
                    tol = min(tol, max(dist - 2.0 * df, 1.0 * df))
                    ambiguous = dist - tol < 2.0 * df
                # the fundamental keeps its full slip window: it defines the family and slip can move it by 1-2 %
                for c2 in self.classes:
                    if c2 == c:
                        continue
                    for o2 in comb[c2]:
                        f2 = o2 * fr
                        if f2 > 0 and abs(f2 - f0) < tol + half_width(f2):
                            ambiguous = True
                if ambiguous and j > 0:                  # ambiguous secondary line: no evidence, dropped
                    continue
                if ambiguous:
                    # the fundamental (j = 0) defines the family and is always kept, but if another family (or the
                    # shaft comb) can also put a line in its window it counts half, so that the family's own
                    # unambiguous harmonics/sidebands decide between the competing explanations.
                    wt = 0.5 * wt
                sel = np.where(np.abs(fgrid - f0) <= tol)[0]
                if len(sel) == 0:
                    sel = np.array([int(round(f0 / df))])
                idx_list.append(sel)
                comp_w.append(wt)
                self.info.append((c, round(order,3), wt, ambiguous))
            fam_slices.append((start, len(idx_list)))
        # expected noise maximum of each window: the magnitude of a noise-only bin is Rayleigh distributed,
        # P(R > x * median) = 2**(-x**2); the median of the maximum over m independent bins is x_m with
        # 2**(-x_m**2) = ln2 / m.  Hann-windowed bins are correlated in pairs -> m_eff = m / 2 (at least 1).
        # Subtracting log(x_m) makes a noise-only window score ~0 whatever its width (speed, slip, geometry).
        m_eff = np.array([max(1.0, len(s) / 2.0) for s in idx_list])
        xm = np.sqrt(np.log2(np.maximum(m_eff / math.log(2), 1.0)))
        self.register_buffer("log_xm", torch.tensor(np.log(np.maximum(xm, 1.0)), dtype=torch.float32))
        S = max(len(s) for s in idx_list)
        idx = np.zeros((len(idx_list), S), dtype=np.int64)
        for i, s in enumerate(idx_list):
            idx[i] = np.concatenate([s, np.full(S - len(s), s[-1])])   # pad by repetition (max unaffected)
        self.register_buffer("idx", torch.tensor(idx))
        # family matrix: weighted mean of component log-ratios (weights normalised within each family)
        Wf = np.zeros((3, len(idx_list)))
        for c, (a, b) in enumerate(fam_slices):
            if b > a:
                ww = np.array(comp_w[a:b]); Wf[c, a:b] = ww / ww.sum()
        self.fam = nn.Linear(len(idx_list), 3, bias=False)
        # 4) noise floor: median of the envelope spectrum between 0.2 x shaft (below that: leakage of the DC/very slow
        #    load changes) and just above the highest template line (the region where the classification happens)
        all_f = np.concatenate([fgrid[s] for s in idx_list])
        lo = max(0.2 * fr, 3 * df)
        hi = min(1.2 * all_f.max() + 2 * fr, FENV / 2 * 0.95)
        self.bg_lo, self.bg_hi = int(math.ceil(lo / df)), int(hi / df)
        # 5) head: Normal = constant log(T_FAULT); fault logits = family score (mean log ratio)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = math.log(T_FAULT)
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.fam.weight.copy_(torch.tensor(Wf, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x[:, :, :WIN]
        x = x - x.mean(dim=-1, keepdim=True)
        e = self.pool(torch.abs(self.fb(x)))                       # (B, K, L) envelope per band
        e = e - e.mean(dim=-1, keepdim=True)                       # remove DC of the envelope
        E = torch.abs(torch.fft.rfft(e * self.hann, dim=-1))       # envelope spectrum, 0.25 Hz bins
        floor = E[..., self.bg_lo:self.bg_hi].median(dim=-1, keepdim=True).values + 1e-12
        R = E / floor                                              # ratio to the robust noise floor
        B, K, _ = R.shape
        peaks = R[..., self.idx].amax(dim=-1)                      # (B, K, ncomp): best bin in each window
        lr = torch.log(peaks) - self.log_xm                        # log(peak / expected noise maximum)
        fam = self.fam(lr)                                         # (B, K, 3)
        return fam.amax(dim=1)                                     # best demodulation band

    def forward(self, x):
        return self.head(self.scores(x))

    def debug(self, x):
        with torch.no_grad():
            x = x[:, :, :WIN]; x = x - x.mean(dim=-1, keepdim=True)
            e = self.pool(torch.abs(self.fb(x))); e = e - e.mean(dim=-1, keepdim=True)
            E = torch.abs(torch.fft.rfft(e * self.hann, dim=-1))
            floor = E[..., self.bg_lo:self.bg_hi].median(dim=-1, keepdim=True).values + 1e-12
            R = E / floor; lr = torch.log(R[..., self.idx].amax(-1)) - self.log_xm
            fam = self.fam(lr); k = fam[0].amax(-1).argmax().item()
            print('fam per band', fam[0].numpy().round(2), 'out', self.forward(x).numpy().round(2))
            for i, inf in enumerate(self.info): print(inf, round(lr[0, k, i].item(), 2))
