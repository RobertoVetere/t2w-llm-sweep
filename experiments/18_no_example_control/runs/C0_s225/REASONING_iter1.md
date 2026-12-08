# REASONING iter1

## What I observed
- The 5 healthy windows (1730/1750 rpm) give v1 logits Normal 3.00, IR <= 0.24, B <= 0.31, OR <= 0.32: wide margin.
- At every ball, IR and OR slot in every band, the z-scored envelope spectrum stays between -0.2 and 0.6.
- The only strong healthy line is about 116 Hz (= 4x shaft) in the 3-6 kHz band, z up to 4.8. Its harmonic at 232 Hz has z of about 2. Neither is near a fault line.
- Cause of the field miss, from the v1 design: the B score is a weighted **mean** of z at 2xBSF, 4xBSF and BSF (weights 1/2.5, 1/2.5, 0.5/2.5). A ball fault often shows only one clear line, because the defect touches the races only when its wandering spin axis lets it, and slip smears the line. With one clear line, v1 needs z > 7.5 at 2xBSF to reach TAU = 3. Ball lines also use the same tolerance as the race lines (1 % + 1 Hz), but balls slip more than races do.

## What I changed (B channel only; IR, OR and Normal are bit-identical to v1)
- New channel `alt_B`: the strongest single line among 2xBSF (primary: one hit on each race per spin revolution) and 4xBSF. It takes the best bin within **2 % + 1 Hz** (ball slip), then the best band.
- B = max(v1 B score, alt_B), and the threshold stays TAU = 3. Frequencies come from `fault_orders()`.
- I left 1xBSF out of the max. It lies about 0.06 orders from BPFI - 3x shaft, which is an IR sideband, so a max over it would let IR faults leak into B. It stays in the v1 mean as before.
- I checked collisions at 1730-1750 rpm. The 2xBSF window is 132-140 Hz, clear of 4x shaft (116 Hz), 5x shaft (144-146 Hz) and BPFI - 1x shaft (127-129 Hz). The 4xBSF window is 265-281 Hz, clear of the 9x and 10x shaft lines and of the IR and OR harmonics.
- I left out the cage sidebands 2xBSF ± FTF. 2xBSF - FTF falls about 3 Hz from BPFI - 1x shaft (inside the Hann main lobe), and 2xBSF + FTF sits next to 5x shaft.

## Expected results
- Healthy cases: all 5 stay Normal. The new B logits are 0.24 / 0.27 / 0.41 / 0.38 / 0.59, against Normal 3.0.
- IR and OR: their scores are unchanged. B can only take a window from IR or OR when alt_B is above both TAU and the IR or OR score. That needs a strong line at 2xBSF or 4xBSF, which IR and OR faults do not produce.
- Sanity check on my own synthetic impulse trains (4 kHz resonance on top of a healthy window; not used to set anything): a 2xBSF train at a level where v1 gives B 1.94 (missed) now gives 3.74 (detected). Synthetic IR and OR trains keep exactly the v1 IR and OR scores, and their B stays at or below 0.44.
