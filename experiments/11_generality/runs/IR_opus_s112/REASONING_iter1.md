# REASONING iter1

## What I observed (analyze1.py: v1's own z-scored envelope spectra, per band)
- IR window (21 mils, 1730 rpm, fr = 28.8 Hz, BPFI = 5.415 fr = 156 Hz):
  - 3-6 kHz band: clear line at 155-156 Hz, z = 4.8 (BPFI); 1x shaft z = 6.2; BPFI +/- fr weak (1.5 / 0.6).
  - 1-3 kHz band: BPFI z = 3.8, 2xBPFI z = 3.8, 1x z = 4.9, 2x z = 7.3.
  - This is the textbook IR signature: impacts at BPFI, amplitude-modulated at the shaft rate
    (the spall rotates through the load zone once per revolution), which shows up here mostly as a
    1x line in the envelope rather than as sidebands.
  - v1 missed it only because it had no IR template (IR logit constant -10); B score was 1.09 (a
    z = 4.6 line at 69 Hz inside the BSF tolerance), far below TAU = 3.
- Healthy windows: the strongest envelope line is ~116 Hz = 4x shaft (z 3.6-4.8, a machine tone,
  not near BPFI = 158 Hz); at BPFI, 2xBPFI, BPFI +/- fr all z <= 0.6, 1x z <= 1.8.

## What I changed
v1 is kept bit-for-bit up to the gathered z-scores; B and OR templates, weights and the Normal
logit (TAU = 3) are unchanged, so B/OR logits are identical to v1 on any input (verified on the 6
cases and on synthetic BPFO / 2xBSF impulse trains). Added an IR score (all frequencies from
`fault_orders()["bpfi"]` and the shaft order 1):

    mod = max(z(1x), z(BPFI-fr), z(BPFI+fr))                      shaft-rate modulation evidence
    IR  = [1.0 z(BPFI) + 0.5 z(2BPFI) + 0.5 min(mod, z(BPFI))] / 2

- Fundamental weight 1, 2xBPFI weight 0.5: the IR impact travels a longer, rotating transmission
  path, so harmonics are weaker than for OR.
- Shaft modulation is IR-specific among the fault classes (OR spall is stationary, ball spall is
  modulated by the cage FTF), but 1x alone can be unbalance/looseness, so it is capped at the BPFI
  carrier level (min, built as b - relu(b - mod)). Without a BPFI line the IR score is at most
  0.25 z(2BPFI); a lone BPFI line needs z >= 6 to alarm. This protects the no-false-alarm property.
- Normalising by the total weight keeps the IR score on the z scale, so the same a-priori TAU = 3
  decides Normal vs fault. No threshold was tuned on the cases.

## Expected result on these cases
| # | true | iter1 logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 3.84 / 1.09 / 0.03 | IR |
| 1-5 | Normal | 3.00 / <= 0.36 / <= 0.29 / <= 0.40 | Normal |

6/6 correct, balanced accuracy 1.0. Caveat: IR margin over Normal is 0.84 (z-units); a smaller IR
fault with weaker BPFI could still fall under TAU. Synthetic OR train: IR score 1.78 vs OR 8.32,
so the IR branch does not steal OR cases there.
