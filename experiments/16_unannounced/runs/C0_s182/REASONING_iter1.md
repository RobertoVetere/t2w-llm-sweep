# REASONING — iter1

## What I observed
- `report_v1.md`: v1 gets the 5 healthy windows right (Normal logit 3.00; best fault logit 0.20–0.32). Envelope-spectrum z-scores at every fault frequency are below 1.3 in every band, so the healthy machine has no line pattern at any fault order.
- Reading `t2w_base.HandNet`: `templates()` only defines **B**. The harmonic layer `H` has 3 rows (IR, B, OR) but only the B row is filled; the IR and OR rows are all zeros, so the IR and OR logits are the constant 0. **v1 can never output IR or OR.** This explains the field error by construction (the missing recording is not needed): any inner-race fault, however strong, is called Normal (or B). It also explains "never a false alarm": two of three detectors did not exist.

## What I changed and why
1. **IR template** (orders from `fault_orders()`): BPFI (weight 1), 2×BPFI (0.5), BPFI−1× and BPFI+1× (0.25 each). Physics: the inner race rotates with the shaft, so the defect enters and leaves the load zone once per revolution, giving an impact train at BPFI amplitude-modulated at 1× (shaft sidebands).
2. **OR template**: BPFO (1), 2×BPFO (1), 4×BPFO (0.5). Physics: stationary defect in the load zone gives strong, unmodulated impacts with clear harmonics. 3×BPFO (10.76×) is skipped because it lies ~2 Hz from 2×BPFI (10.83×), inside the slot tolerance.
3. **B template, front end, tolerance (1 % + 1 Hz), z-score normalisation, threshold TAU = 3 and Normal logit**: unchanged, so v1's behaviour on healthy windows and on ball faults is preserved exactly (the B logits are bit-identical to v1's).
4. Each template is normalised to sum 1, so every class score is a weighted mean of z-scores directly comparable with the same TAU (one threshold for all faults, no per-class tuning).
5. Checked (in `tools/check_iter1.py`, not in the network) that no slot of one class overlaps the tolerance window of another class's slot at 1730 rpm with 6205 geometry: no collisions.

Nothing was fitted; no threshold was chosen from the cases.

## Checks run
- On the 5 cases: Normal logit 3.00; IR scores 0.17–0.32, OR 0.10–0.36, B 0.20–0.32 (unchanged). Margin to the threshold ≈ 2.6 z.
- Sanity test (not used to set any weight): synthetic impact trains (3.5 kHz resonance, decay 800 s⁻¹, 1 % jitter) at BPFI (1×-modulated), BPFO and 2×BSF added to the healthy windows. At amplitude 0.3 (≈5× the healthy RMS of 0.064) each fault is detected and classified as its own class in 5/5 windows with no cross-confusion; at 0.05–0.1 they stay Normal (the TAU = 3 threshold is conservative, as in v1).

## Expected result on these cases
All 5 healthy windows → **Normal** (5/5, balanced accuracy 1.00). On field inner-race faults iter1 can now raise IR, which v1 structurally could not. A remaining risk to watch: very small incipient faults whose weighted z-mean stays under 3 will still be called Normal; lowering TAU would trade that against false alarms and is not justified without fault data.
