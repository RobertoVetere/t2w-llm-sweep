# REASONING iter1

## What I observed
- v1 chops the 4 s window into 0.5 s chunks: the envelope spectrum then has 2 Hz resolution and its grid starts at
  5 Hz. At 500 rpm (8.33 Hz shaft), FTF = 3.44 Hz is out of the grid and 2BSF (45 Hz) with its FTF sidebands
  (41.6 / 48.4 Hz) cannot be resolved. The design was for an 1800 rpm motor; at axle speeds it sees nothing (all six
  windows give logits ~[3, 0.03, 0.03, 0.03]). v1 also crashes at 2000 rpm (3*BPFI is above its 600 Hz grid).
- Healthy axlebox windows are very impulsive (kurtosis up to 2000 in high bands: track/rail-joint impacts), but
  not periodic at bearing frequencies: with the whole 4 s envelope spectrum, no healthy line rises above ~4.3x
  the spectrum median.
- Case 0 (roller fault), 4 s envelope spectrum, my analysis scripts in `tools/`:
  - 1-6 kHz bands: very strong cage line FTF (12x median at 3.44 Hz = 0.413x) and 2FTF (5-7x), plus a family around
    2BSF, 4BSF, 6BSF, 8BSF smeared by FTF sidebands (3.5-5x). This is the textbook rolling-element signature:
    the damaged roller strikes the races at 2xBSF and is carried by the cage in and out of the load zone, so its
    impacts are amplitude modulated at FTF.
  - 6-16 kHz: strong comb at 51.3, 102.6, 153.9 Hz = BPFO with ~0.5 % slip (11-12x median). BPFO = NB x FTF is the
    cage-locked roller pass rate. A pure outer-race spall would give this comb with constant amplitude (fixed in the
    load zone) and no FTF modulation; here the same window is dominated by FTF modulation, so the source travels
    with the cage. A naive envelope classifier would call case 0 OR.

## What I changed
1. Whole 4 s window, one envelope spectrum (0.25 Hz resolution, zero-padded to 0.0625 Hz bins); envelope rate
   raised to 3 kHz so every template line is observable up to 2000 rpm.
2. Each fault line is measured as peak / LOCAL median of the envelope spectrum (+-30 % of the line, at least
   8 resolution cells): robust to the impulsive track noise and to the sloping floor of the envelope spectrum
   (a global median made low lines look strong: a synthetic OR fault at 2000 rpm otherwise opened the cage gate).
3. Line evidence = ReLU(A - 3): for Rayleigh noise P(A > 3 median) = 0.2 % per bin. Slip tolerance 1.5 % + 1 cell.
4. B template gained the 2BSF +- FTF sidebands; IR and OR templates kept as in v1; a CAGE family (FTF, 2FTF).
5. Cage-modulation gate g = clamp((cage - 4)/(8 - 4), 0, 1), cage = mean strength of FTF and 2FTF in the best band.
   4 = healthy cage-rattle level (just above noise A0 = 3; healthy windows here reach 3.2), 8 = dominant modulation.
   B = B-comb + g * OR-comb, OR = (1 - g) * OR-comb. With no FTF modulation (any real fixed outer-race defect) OR is
   exactly as before.
6. Normal = TAU = 1 (lines on average ~4x the local median, per-bin noise probability 1.5e-5).
All frequencies come from `t2w_base.fault_orders()` and rpm; nothing is fitted.

## Expected result on these cases
| case | true | logits (N, IR, B, OR) | predicted |
|---|---|---|---|
| 0 | B | 1.00, 0.44, 7.55, 0.00 | B (cage 8.7, gate open) |
| 1-5 | Normal | max fault logit 0.44 | Normal |
All 6 correct (balanced accuracy 1.0); healthy margin ~0.56 below TAU, case 0 margin 6.5.

## Checks of IR/OR preservation (synthetic, `tools/synth*.py`; impulse trains added to healthy windows)
- OR (constant amplitude at BPFO) and IR (BPFI, 1x modulated): detected at 500, 1000, 2000 rpm and at 200 rpm when
  the impacts are not tiny; cage line stays 1.6-3.4, so the gate stays closed and OR is not stolen by B.
- v1 detects none of these synthetic faults at any of these speeds and crashes at 2000 rpm.
## Known weaknesses
- At 200 rpm a 4 s window holds only ~5.5 cage revolutions, so weak roller faults are hard to see there.
- A cage fault alone (strong FTF, no impacts) is not a class; it would only reach B if a fault comb is present.
- The gate moves BPFO evidence to B when FTF is strong; an OR fault with a simultaneously damaged cage would be
  called B.
