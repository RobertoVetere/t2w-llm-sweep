# REASONING — iter1

## What I observed
- **Root cause of the miss:** in v1, `templates()` only defines the **B** class. The IR and OR logits are
  the constant 0, so v1 can never report an inner-race or outer-race fault, however strong the evidence.
  The "never a false alarm" record is partly because two of the three fault outputs are switched off.
- Envelope z-spectrum of the IR window (rpm 1730, fr = 28.83 Hz), computed with v1's own layers
  (`analyze.py`):
  - BPFI (5.415x = 156 Hz): z = 3.9 in band 1–3 kHz and 5.2 in band 3–6 kHz.
  - 2xBPFI (311 Hz): z = 3.9 in band 1–3 kHz.
  - Strong 1x/2x shaft lines (z 4–7.7): shaft modulation, typical of an inner-race defect that rotates
    through the load zone.
  - A line at 69 Hz (2.39x) is BPFI − 3fr (2.415x), a sideband, but it falls within tolerance of BSF
    (2.357x). That is why v1 gave B a score of 0.83. The B template gives BSF half weight, which keeps it
    well below TAU.
- Healthy windows: no fault line goes above z ≈ 0.6. The strongest line is **4x shaft (~116 Hz, z up to 4.6)**
  in the 3–6 kHz band. Any new template must stay away from integer shaft harmonics.
- **Line collision:** 3xBPFO = 10.75x and 2xBPFI = 10.83x fall within the 1 % + 1 Hz tolerance of each other.

## What I changed
1. **New IR template:** BPFI and 2xBPFI, weight 1 each, normalised to a weighted mean of z-scores so it
   compares directly with TAU = 3, as in v1. The BPFI "harmonic" is now a **family** {BPFI, BPFI ± 1x shaft}
   whose bins are pooled with a max. The physical reason is load-zone modulation: the defect rotates with the
   shaft, so its energy may sit on the carrier or on the first sidebands. Sidebands are not attached to
   2xBPFI because 2xBPFI ± fr comes within tolerance of the 10x/12x shaft harmonics, which exist in healthy
   machines. 3xBPFI is left out because it is above ~450 Hz, where the envelope low-pass and impulse decay
   attenuate it.
2. **New OR template:** BPFO and 2xBPFO, equal weights. 3xBPFO is excluded because of the collision with 2xBPFI.
3. **B template, filter bank, envelope, Fourier stage, z-score, tolerance (1 % + 1 Hz), best-band max, Normal = TAU:
   unchanged.** The gather stage now accepts slots made of a union of line positions. That is a generalisation
   only; B slots are byte-identical in content to v1's.
- Every frequency comes from `t2w_base.fault_orders()` multiplied by `rpm/60`. No thresholds were added;
  TAU stays the a-priori 3σ.

## Effect on other classes (by reasoning)
- B: same template and same weights, so the same B score as v1. A B fault could only be taken by IR/OR if it
  produced lines at BPFI(±fr)/2xBPFI or BPFO/2xBPFO above 3σ on average. None of those coincide with BSF
  multiples (2.36, 4.71, 9.43) within tolerance.
- OR: v1 could never detect it, and iter1 can. Residual risk: an OR fault with a very strong 3xBPFO also
  feeds IR's 2xBPFI slot. IR would then need its BPFI family to be high too, so OR should still win.
- Healthy: IR/OR scores on the 5 healthy windows are ≤ 0.47, far below TAU = 3.

## Expected result on these cases
| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 3.88 / 0.83 / 0.01 | IR |
| 1–5 | Normal | 3.00 / ≤0.47 / ≤0.30 / ≤0.31 | Normal |

All 6 correct (balanced accuracy 1.0). The IR margin is modest (3.88 vs 3.0). With rpm misreported by up to
+20 rpm it still holds (3.6 at 1750), but the IR window is lost if the stated rpm is wrong by ≳ 2 %. That
is a limit of the 1 % tolerance, not of the templates.
