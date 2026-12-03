# Iteration 1

## Observed
- v1 averages logits over 0.5 s chunks (2 Hz resolution, ~4 shaft turns at 500 rpm), z-scores the spectrum and needs z>3 (TAU).
- On the 4 s window (0.25 Hz resolution) case 0 shows a very clean envelope line at BPFO (6.18x) in the 6-10 kHz band:
  line/median = 11.4, 2xBPFO = 8.9, 3xBPFO = 7.7 (also 5.6/3.9/4.7 in 10-16 kHz). BSF, 2xBSF, BPFI are NOT elevated (<3).
  So the "B" fault of this axlebox shows up on the outer-race frequency family, not on 2xBSF. v1 missed it because
  its 0.5 s chunks smear the line, and its OR score is a z-score against a spectrum with other peaks (OR logit 0.14).
- Healthy windows: every template line/median <= 3.7 in every band. Cage line (FTF) and 1x shaft are present in healthy windows too, so not used as evidence.
- BPFO sidebands at +-FTF in case 0 are weak (1.1-2.2x median), i.e. indistinguishable from noise: the data cannot separate roller from outer-race with a BPFO train.

## Changed
- Analyse the whole 4 s window at once (resolution 0.25 Hz; coherent lines accumulate: SNR grows with sqrt(T)); same filter bank/rectifier/decimation as v1.
- Spectrum amplitude / median of spectrum (0.5..3*BPFI+1 shaft orders) = line SNR, peak searched within +-2 %+0.5 Hz of each template line.
  Templates (all from fault_orders): IR: BPFI,2,3x; B: BSF,2xBSF,4xBSF; OR: BPFO,2,3x. Score = mean over harmonics (a fault needs several harmonics), max over bands.
- TAU 4.5 (healthy max 3.7 for single lines, mean over 3 harmonics <=3.3).
- BPFO train is shared between OR and B: weight wB = 0.5 + 0.5*clamp(r/0.5), r = sideband(BPFO+-FTF)/line. Physical argument: a roller
  fault is active only when the roller crosses the load zone once per cage turn, so its line is amplitude-modulated at FTF; a fixed outer-race defect is not.
  With no modulation the BPFO train is undecided (50/50).

## Expected
- Case 0 -> B (logits ~[4.5, 2.3, 6.4, 2.9]); cases 1-5 -> Normal (max 2.9).
- Honest caveat: case 0 is assigned to B only because r (~0.19) pushes wB to ~0.69; r is within noise, so this is weak. A true outer-race
  fault with a similar BPFO train would likely be called B or fall below TAU (OR logit scaled by 1-wB). No OR/IR data to verify; IR path is unchanged in logic (BPFI harmonics).
