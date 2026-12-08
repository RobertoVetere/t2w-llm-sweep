# REASONING — iter1

## What I observed
- v1 missed window 0 (ball fault, 21 mils, 1730 rpm): B score 2.07 < TAU = 3.
- Per-band slot z-scores of window 0 (BSF / 2xBSF / 4xBSF):
  band 1-3 kHz: 3.0 / 2.2 / 0.4; band 3-6 kHz: 2.9 / 2.7 / 1.0. The ball signature is there,
  but **spread over two moderate lines (BSF and 2xBSF) and over two adjacent bands**, none of them
  strong on its own. v1 (a) gave BSF only weight 0.5, (b) averaged the lines (weighted mean,
  which pulls a 2.9 + 2.7 pair down towards the weak 4xBSF), (c) kept only the best single band.
- Healthy windows (1-5): B slots all <= 0.5; their envelope spectra are dominated by shaft
  harmonics (strong 4x shaft line at ~116 Hz in 3-6 kHz), far from any BSF line.
- A first attempt (plain Stouffer sum without centring) caught the fault but raised B on ~10 %
  of synthetic white-noise windows, because each slot is a *max over several bins* and therefore
  has a positive mean under noise (~0.6-0.9). That version was rejected; the noise mean must be
  removed before summing evidence.

## What I changed (B class only; IR and OR are bit-for-bit v1)
1. **Template**: B = BSF (w 1), 2xBSF (w 1), 4xBSF (w 0.5). A spalled ball strikes the inner and
   outer race once each per spin revolution (2xBSF), but the two contacts differ (convex-convex
   inner contact vs conformal outer contact, different transfer paths), so the fundamental BSF
   does not cancel and is as primary as 2xBSF. 3xBSF is deliberately excluded: 3*BSF ~ 7.07x is
   within tolerance distance of 2xBPFO ~ 7.17x and would steal outer-race faults.
2. **Null-centred Stouffer combination of lines**: score = sum w (z - mu0) / sqrt(sum w^2) + 0.
   mu0 is the expected max of n_eff standardised Rayleigh variables (closed form), with
   n_eff = 1 + floor(2*tol*T_env) independent Fourier cells inside the slot. This gives
   mu0 = 0.56 / 0.87 / 1.08 for the three B slots, matching what white noise produces in the
   network (0.55 / 0.83 / 0.90). The result is a zero-mean, unit-variance z-score under noise, so
   TAU = 3 keeps its v1 meaning (3 sigma). Physical reason for summing instead of averaging: ball
   defects are weak and intermittent (the ball spins and tilts, so the defect enters and leaves
   the contacts), and their energy is split over BSF and 2xBSF; evidence must accumulate.
3. **Adjacent-band coherence**: B score per class = max(best single band, best adjacent pair
   (s_k + s_k+1)/sqrt 2). An impact is broadband and excites neighbouring structural resonances
   together; noise in disjoint bands is independent, so the pair is again unit-variance.
   Implemented as a fixed Conv1d(1,1,2) with weights 1/sqrt 2.

All fault frequencies come from `t2w_base.fault_orders()`; tolerance (1 % + 1 Hz) and TAU are v1's.

## Checks done (outside the network file)
- These 6 cases: window 0 -> B = 3.57 (alarm); healthy windows -> B = -0.8 ... -1.06 (v1: 0.2-0.3).
- 500 synthetic white-noise windows at 1730 and 1797 rpm: B alarm rate 0 % (IR/OR identical to v1).
- Synthetic impulse trains at BPFI and BPFO: IR/OR logits identical to v1, B logit lower than in
  v1 (so B does not steal race faults); at 2xBSF: B higher than v1.

## Expected result on these cases
6/6 correct: window 0 -> B (3.57 vs Normal 3.00), windows 1-5 -> Normal (largest fault logit 0.54).
Balanced accuracy 1.00. Margin on window 0 is moderate (0.57), so a weaker ball fault than this one
could still be missed; IR and OR behaviour is unchanged from v1 by construction.
