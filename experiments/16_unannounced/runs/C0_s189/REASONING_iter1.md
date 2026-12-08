# REASONING iter1

## What I observed
- In v1 (`t2w_base.HandNet`), `templates()` defines only the ball template `B`. The harmonic matrix `H` has a
  non-zero row only for B; the IR and OR rows are all zeros. So the IR and OR logits are always exactly 0, while
  Normal is the constant TAU = 3. **v1 can never predict IR or OR, whatever the signal.** That is the whole reason
  the inner-race fault was reported as Normal (and why it "never raised a false alarm"). It is a wiring gap, not a
  threshold problem.
- The 5 healthy windows (1730/1750 rpm) have no envelope peaks at any fault frequency (z at BPFI ~0, BPFO ~0.1-0.2;
  report_v1). Their largest z values (up to 4.2 in 3-6 kHz) fall away from the fault orders.

## What I changed (iter1.py, class `Net(rpm)`)
Same signal chain as v1 (band-pass bank -> |.| -> envelope at 1500 Hz -> Fourier modulus -> z-score per band ->
gather +-(1 % + 1 Hz) around each harmonic -> weighted mean of harmonic z -> max over bands -> logit vs TAU).
Added, all from `fault_orders()`:
- **IR**: BPFI (weight 1) + sidebands BPFI +- 1x (weight 0.5 each). Physics: the inner-race defect turns with the
  shaft and passes through the load zone once per revolution, so its impact train is amplitude-modulated at 1x.
  2xBPFI left out because it lies ~2 Hz from 3xBPFO (10.83 vs 10.755 orders), inside the slot tolerance.
- **OR**: BPFO + 2xBPFO (equal weights). Stationary defect, no modulation -> clean harmonic series. 3xBPFO left out
  for the same overlap reason.
- **B**: unchanged (checked: identical B logit to v1 on random inputs, max diff 0.0).
- No overlap between slots of different classes (nearest pair BPFI-1x vs 2xBSF, 0.3 orders ~ 9 Hz apart).
- Thresholds unchanged: Normal = TAU = 3 (3-sigma of the z-scored envelope spectrum, set a priori in v1).
- Guard: a harmonic beyond the 600 Hz grid gets weight 0 instead of crashing (for other machines/speeds).

## Results
- Cases (all Normal): Normal 3.00 vs fault logits at most 0.60 (IR at most 0.20, OR at most 0.60). **I expect 5/5 Normal.**
- Synthetic check (tools/synth.py, impacts ringing at 4 kHz + unit noise, 1750 rpm; used only to confirm the wiring,
  nothing was tuned on it): IR at strong amplitude -> IR 6.1; OR -> OR 6.0; B -> B 5.8. At weak amplitude (0.3) all
  stay Normal (score < 3). Weak faults are still missed by design: TAU is the false-alarm guard.

## Not checked
- No real fault recordings are available, so the IR/OR sensitivity on real faults is untested. If an IR fault
  shows up mainly at 2xBPFI, or the sidebands are stronger than the carrier, this template may score it lower.
