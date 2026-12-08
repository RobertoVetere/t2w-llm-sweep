# REASONING iter1

## What I observed
- v1 gets the 5 healthy windows right (Normal logit 3.0 vs. fault scores <= 0.38).
- Inside v1, the z-scores at the ball lines (BSF, 2xBSF, 4xBSF) in healthy windows are all below 0.7.
  The only strong envelope line in this machine is near 4x shaft (~114-116 Hz, z up to 5.3 in the
  3-6 kHz band), far from every fault line (nearest: BPFO at 3.585 orders, ~10 Hz away; 2xBSF at 4.71 orders, ~22 Hz away).
- v1's B score is a weighted mean of BSF (0.5), 2xBSF (1) and 4xBSF (1), divided by 2.5. A ball fault that
  shows one clear line (e.g. 2xBSF at z = 5) and nothing at the others scores 5/2.5 = 2 < TAU = 3 and is missed.
  This is the typical ball-fault picture: the defect on a ball enters and leaves the rolling track as the
  ball spin axis wanders, and the ball is carried in and out of the load zone at FTF, so impacts come in
  bursts and the envelope spectrum shows one dominant line, not a clean comb. Also v1's 1 % + 1 Hz window is
  narrow for ball lines, whose frequency depends on the real contact angle and on ball skidding.

## What I changed (`iter1.py`)
- v1 is embedded unchanged (`HandNet`); the IR and OR scores and the Normal constant TAU are identical.
- New ball path, per band: max over single lines of weight x peak z:
  - 2xBSF, weight 1 (a spalled ball hits both races once per spin revolution: the main line);
  - BSF and 4xBSF, weight 0.75 (weaker lines; alone they need z >= 4 to call B).
  - Ball-line tolerance 2 % + 1 Hz (twice v1's relative tolerance, for ball slip / contact-angle variation).
- B score = max(v1 comb mean, single-line evidence), so every window v1 called B is still called B.
- Lines deliberately excluded because they fall within ~0.1 orders of race lines and would steal IR/OR faults:
  3xBSF (~2xBPFO), 2xBSF-FTF (~BPFI-1), 2xBSF+FTF (near BPFI). All lines come from `fault_orders()`.

## Expected result on these cases
- All 5 healthy windows stay Normal: new B logits are 0.26-0.82, max margin to TAU about 2.2 sigma.
- Synthetic checks (healthy window + injected impacts, not used to set anything): pure BPFO / BPFI trains are
  still classified OR / IR with the same logits as v1; a 2xBSF train is called B with a higher score than v1;
  an FTF-modulated, 1.5 %-slipped 2xBSF train roughly doubles its B score vs. v1 (still below TAU at very
  low amplitude, so the gain in sensitivity is real but limited).

## Not verifiable here
- No fault recordings exist, so the improvement on the field ball fault and the absence of IR/OR -> B
  stealing on real race faults are argued, not measured. Ball faults whose energy shows up only at race
  lines or not at all in the envelope remain undetectable by this design.
