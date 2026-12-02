# REASONING iter1

## What I observed (analysis scripts outside the network, by inspection)
Envelope spectra (z-scored, same front end as v1) of the 6 windows:

- **Healthy windows (1-5)**: the only strong line is ~116 Hz (= 4x shaft) in the 3-6 kHz band
  (z 4-5), plus its 2x. Everything at FTF / BSF / 2xBSF is z < 0.7.
- **Ball fault (window 0, 21 mils, 1730 rpm, fr = 28.8 Hz)**:
  - FTF = 11.5 Hz: z 4.5 (band 1-3 kHz) and 4.7 (3-6 kHz); 3xFTF (34 Hz) z 4.2.
  - A line at **65 Hz** (z 4.7) and its double at ~130 Hz (z 3.3), with ~140 Hz (= 130 + FTF).
    Kinematic BSF is 68.0 Hz, 2xBSF 135.9 Hz: the observed ball-spin lines sit ~4 % *below* kinematics.
  - v1 missed it because (a) its B template ignored the cage frequency, which is the strongest
    ball-fault evidence here, and (b) its 1 % symmetric tolerance excluded the slipped BSF line;
    it also leaned on 4xBSF (z ~1). v1's B score was 1.35 < TAU = 3.

## What I changed and why (only the B path)
1. **Cage modulation (FTF) added to the B template, weight 1.** A damaged ball is carried through
   the load zone once per cage revolution, so its impacts are amplitude-modulated at FTF. Race
   defects do not produce an FTF line (outer race is fixed; inner race modulates at 1x shaft).
2. **Ball-family slots widened downward only, SLIP = 3 %.** Balls and cage can only run slower than
   kinematics (slip under load, uncertain effective pitch / contact angle); 1-3 % is the usual range,
   I take the upper end. Upward tolerance stays at v1's 1 % + 1 Hz.
3. **4xBSF dropped.** A ball defect rolls in and out of contact, giving softer impacts whose high
   harmonics decay; keep BSF (asymmetric hit on one race) and 2xBSF (hits both races), weight 1 each.
4. **Guard against IR/OR/shaft lines.** Any B bin within the Hann main-lobe half-width (2/T = 4 Hz)
   of a shaft harmonic (1-4x), of n*BPFI + k*1x (n = 1..3, |k| <= 2) or of n*BPFO + k*1x (n = 1..3,
   |k| <= 1) is removed from the B slots. Wider slots therefore can never be fed by an IR or OR
   signature or by shaft harmonics (with this geometry it trims 2xBSF, which otherwise reaches
   BPFO + 1x). A harmonic whose slot becomes empty (or falls below the 5 Hz grid) is dropped and the
   remaining weights are renormalised.
5. Everything else (filters, envelope, Fourier, z-score, IR and OR templates, TAU = 3) is
   unchanged. I checked numerically that Normal/IR/OR logits are identical to v1 on random inputs,
   so v1's IR and OR behaviour is preserved exactly; the only way an IR/OR window could change class
   is if its B score now exceeds both TAU and its own IR/OR score.

All frequencies come from `fault_orders()`; the guard radius from the window length.

## Result on these cases
| # | true | v1 | iter1 logits N/IR/B/OR | iter1 |
|---|---|---|---|---|
| 0 | B | Normal | 3.00 / 0.79 / **3.49** / 1.70 | B |
| 1-5 | Normal | Normal | 3.00 / <=0.29 / <=0.24 / <=0.42 | Normal |

Expected 6/6 correct (balanced accuracy 1.0). B slot values for window 0 (best band 3-6 kHz):
FTF 4.65, BSF 4.74, 2xBSF 1.07 -> mean 3.49.

## Caveats / ideas for next iterations
- B margin over TAU is only 0.49, and it relies on FTF + slipped BSF; a smaller ball fault may
  still fall under 3. Adding 3xFTF (observed z 4.2) or the 2xBSF +- FTF sidebands would strengthen
  it, but 3xFTF sits 5.6 Hz from 1x shaft, so I left it out until there is IR evidence to check it.
- At low speed (< ~900 rpm) FTF falls below the 5 Hz grid and is dropped; the B score then
  rests on BSF alone.
- Risk for unseen IR/OR windows: one with a wide low-frequency envelope hump could raise the FTF
  slot. The guard does not cover that case.
