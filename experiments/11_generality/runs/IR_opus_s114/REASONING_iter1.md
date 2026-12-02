# REASONING iter1

## Observed (separate analysis scripts in `tools/`, nothing copied into weights)
- v1's IR logit is a constant -10, so the IR window (14 mils, 1730 rpm) fell back to Normal (TAU = 3).
- IR window: RMS ~4x the healthy windows, kurtosis 14 (healthy ~2.95) -> strongly impulsive.
- Its envelope spectrum (1-3 kHz and 3-6 kHz bands) shows the classic inner-race pattern: the carrier
  BPFI = 5.415 x fr (156 Hz, z 3.7-4.0), a comb of lower sidebands BPFI - n fr (127, 98, 69.6 Hz,
  z ~3.7-4.3) and the shaft harmonics 1x, 2x (z 4-5.8). The upper sideband BPFI + fr is weaker (z 1.3-1.6);
  2xBPFI is absent (z < 1.2).
- BPFI - 3 fr (2.415 orders) sits within the 1 %+1 Hz window of BSF (2.357 orders): this is why v1's B
  logit rose to 1.3 on the IR window. It is a geometric coincidence (bpfi - bsf ~ 3 for this bearing).
- Healthy windows have z up to 5 at ~4 x fr in the 3-6 kHz band (not a fault line) and z < 0.5 at all
  BPFI-related lines.

## Changed
Only the IR row; filter bank, envelope, spectrum, z-score, B/OR templates, head and TAU are unchanged
(B and OR logits are bit-for-bit those of v1 on all 6 windows).
- IR template from `fault_orders()['bpfi']`: carrier BPFI (weight 1) + first shaft-rate sideband pair,
  read as max(BPFI - fr, BPFI + fr) (weight 1). Physics: the inner-race defect rotates with the shaft
  through the load zone, so its impact train is amplitude-modulated at fr; which sideband dominates
  depends on load-zone phase, hence the max.
- The second pair (weight 0.5) is in the code but each candidate line is dropped automatically if its
  +-(1 %+1 Hz) window could overlap a B/OR template line, BSF, 3xBSF, FTF or a shaft harmonic 1x-4x,
  checked conservatively at 600 rpm. For the 6205 both n=2 lines are dropped (3.415 ~ BPFO 3.585,
  7.415 ~ 2xBPFO 7.170), and n=3 is never used (~BSF). This keeps IR evidence disjoint from B/OR, so
  v1's B/OR behaviour is preserved; another geometry may keep them.
- IR score = weighted mean of z-scores vs. the same a-priori TAU = 3 -> no new threshold. Requiring
  carrier and sideband together prevents a single spurious line from firing IR.

## Expected on these cases
All 6 correct: IR window IR logit 3.69 > Normal 3.0 (B 1.30, OR 0.10); healthy windows IR 0.07-0.20,
Normal wins with margin > 2.6. Balanced accuracy 1.0.
Caveat: the IR margin is only ~0.7 z; smaller faults (7 mils) or a window where the defect's sidebands
are weak may still fall below TAU. Shaft harmonics (the strongest IR evidence here) were deliberately not
used because they appear in every faulty/unbalanced machine and are not IR-specific.
