# REASONING iter1

## What I observed (analysis scripts kept outside the network, in /tmp)

1. **v1's "OR" call on the ball window is a noise-level decision.** In band 1-3 kHz the strongest
   envelope lines are BPFO (z 3.2) and 2xBPFO (z 2.8). OR score 3.01 against Normal 3.00.
   - On white noise (synthetic, no lines), v1's OR score (mean of 2 slot maxima, max over 5 bands)
     reaches 2.8-3.0, and IR/B reach about 2.0-2.7. So 3.01 sits at v1's own noise ceiling for OR.
   - The B window's envelope spectrum has no dominant line, so LayerNorm does not shrink the noise.
     In healthy windows the strong 4x-shaft line (about 116 Hz, z about 12) inflates the std and keeps
     the noise z near 0. This explains why v1 "never raises false alarms" on healthy windows but sits
     on the edge here.
   - The peaks in the B window line up with harmonics of the cage frequency FTF (4, 6, 7, 9, 11, 14 x FTF),
     and BPFO = Nb x FTF is one of them. That fits a ball defect riding with the cage. But these
     peaks are only about 2-3 z, so I could not separate them from the noise in a robust way
     (an on-comb/off-comb contrast failed: the off-comb bins are also raised). I did not use them.
2. **The ball fault shows up as non-periodic energy at high frequency.**
   - Energy in 1-3 kHz is 20x the healthy level, and 3-6 kHz is 5x.
   - Kurtosis stays about 3, so the impacts are not sharp, isolated spikes.
   - The ratio 10·log10(E(>1 kHz)/E(<1 kHz)) is 3.2-3.9 dB on the 5 healthy windows and **12.5 dB** on the
     ball window.
   - This is the textbook ball-fault picture. The ball spins about a wandering axis and slips, so the
     defect hits the races irregularly. The impacts excite structural resonances but leave no stable
     line comb in the envelope spectrum.

## What I changed (`iter1.py`, class `Net(rpm)`)

- v1 (`HandNet`) is kept **unchanged**: all fault frequencies still come from `fault_orders()` through
  `templates()`.
- **New path: HF/LF energy ratio.**
  - A low-pass FIR at 1 kHz with unit DC gain gives the rotor-dynamics band. 1 kHz is v1's lowest band
    edge, and it is above about 30x shaft speed.
  - The complementary high-pass (x - LP) gives the structural resonance band.
  - The ratio is dimensionless and measured inside the same window, so sensor gain and machine size
    cancel out.
- **Gate g:** a ramp from 9 to 11 dB around **10 dB**. 10 dB means the HF energy is an order of magnitude above the
  rotor vibration. A healthy bearing's rolling noise is of the same order as the rotor vibration.
- **Ball fallback logit = g·(TAU + 0.5).** The 0.5 is about one per-band noise std of a class score. When there
  is excess HF energy and no periodic signature, the window is called a ball fault.
- **Explain-away to protect IR/OR:**
  - Each unit by which the IR or OR score exceeds **its own noise ceiling** is subtracted from the fallback.
  - The ceiling is μ_slot + 3.5·σ_slot·sqrt(Σw²)/Σw. It uses Rayleigh order statistics for a slot
    (max of 2-3 cells: μ≈0.75, σ≈0.8) and the template weights from `templates()`.
  - This gives a ceiling of 2.23 for IR and 2.73 for OR.
  - Result: the fallback beats OR only while the OR score is below about 3.12, and it never overrides a v1 IR
    call (it would need IR < 2.86 < TAU).
  - Real IR/OR line combs therefore keep v1's decision.

## Expected result on these cases

| # | true | iter1 logits N/IR/B/OR | pred |
|---|---|---|---|
| 0 | B | 3.00 / 0.93 / **3.22** / 3.01 | B |
| 1-5 | Normal | v1 logits unchanged (HF/LF 3.2-3.9 dB, g = 0) | Normal |

All 6 should be correct (balanced accuracy 1.0). The B window wins by only 0.21 logit.

**Synthetic check, not the cases.** I injected impulse trains exciting a 3 kHz resonance, at BPFO and at BPFI.
- Moderate and strong OR faults (OR score 4.5-8.4) stay OR.
- IR faults with score ≥ 3.07 stay IR.

## Risks / limits

- **The gate is absolute (10 dB).** These machines would trigger it on their background alone:
  - backgrounds dominated by broadband or sensor noise (white noise alone gives about 13.6 dB);
  - gearboxes and pumps with strong HF content.
  They would get B false alarms.
- **Other causes of non-periodic HF energy** (poor lubrication, a generally rough bearing) will be called B.
- **IR/OR faults too weak for v1 to detect** (v1 said Normal) but with high HF energy will now be called B.
  That is a wrong class, but no longer a missed fault.
- **Remaining margins are small:**
  - the B window passes the gate by 1.5 dB (12.5 dB vs the 11 dB ramp top);
  - B beats OR by only 0.21 logit.
  Milder ball faults may still be missed.
