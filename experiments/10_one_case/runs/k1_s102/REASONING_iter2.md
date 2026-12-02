# REASONING iter2

## What I observed
I wrote analysis scripts in /tmp/k1s102. None of them were used to set weights.

- **iter1 already classifies all 6 cases correctly** (report_iter1: balanced accuracy 1.00). There is no
  remaining error on these cases, so iter2 does not change the decision logic for them.
- **iter1's weak point is transfer, not these cases.** Its ball path is gated only on
  10·log10(E(>1 kHz)/E(<1 kHz)) ≥ 10 dB.
  - White noise alone gives 13.6-14.3 dB on that ratio (checked: 5 white-noise windows).
  - So a machine with a noisy sensor, a long cable, or a noisy acquisition chain would get "ball fault"
    false alarms. That breaks v1's main property, which is no false alarms.
- **Band power densities of v1's 5 bands, divided by the mean density from 1 to 22 kHz:**

  | Signal | Densest band | Concentration (max density / mean density) |
  |---|---|---|
  | Ball window | 1-3 kHz, 7.7x the mean | 8.2 dB |
  | Healthy windows | 3-6 kHz, ~3.5x the mean | 4.6-5.5 dB |
  | White noise | none (all bands about equal) | about 0 dB |

  The ball fault's extra energy sits in one structural resonance (2-4 kHz). Mechanical vibration is
  always shaped by resonances; electronic noise is flat.
- **Envelope spectra** (1-3 and 2-4 kHz) of the ball window peak at BPFO / 2xBPFO and at about
  0.6x and 14.3x shaft, all at z of about 4.
  - There is no clean 2xBSF or FTF comb, so there is still no robust periodic ball signature to add.
  - I agree with iter1 that the comb is not robust.

## What I changed (`iter2.py`, class `Net(rpm)`)
v1 (`HandNet`) is used unchanged. All fault frequencies still come from `fault_orders()` through `templates()`.

1. **Resonance-concentration gate (new).**
   - C = (power density of the densest v1 band) / (bandwidth-weighted mean density over 1-22 kHz).
   - It reuses v1's own band-pass kernels. They have unit energy, so a band's output power is its mean
     power density, and white noise gives C = 1 exactly.
   - **Why:** an impact is a short force pulse that rings a structural resonance, so its energy is
     concentrated in one band. A flat HF spectrum is sensor or electronic noise, not a defect.
   - **Threshold:** C ≥ 2 (3 dB, density doubled), with a ramp from 2 to 4 dB.
   - The ball fallback now needs both gates: g = g_HF/LF · g_conc.
2. **Speed-aware rotor/structure split.**
   - f_split = max(1 kHz, 30 × shaft speed).
   - **Why:** rotor-dynamic content (shaft harmonics, looseness, vane and gear passes) scales with speed,
     while structural resonances do not. On a faster machine, shaft harmonics must not be counted as
     impact energy.
   - It equals 1 kHz for every speed up to 2000 rpm, so it is identical to iter1 here.
   - Note: v1 itself raises an error above about 2200 rpm, because 3xBPFI falls off its 600 Hz envelope
     grid. This is a v1 limitation that I did not touch.
3. **Kept from iter1 without changes:** the 10 dB HF/LF gate, the IR/OR noise ceilings (Rayleigh order
   statistics), the ball fallback TAU+0.5, and the explain-away by IR/OR excess.

## Checks (not used to set anything)
| Signal | HF/LF | Concentration | Prediction |
|---|---|---|---|
| Ball window | 12.5 dB | 8.2 dB, about 4 dB above the gate | B (logits 3.00 / 0.93 / **3.22** / 3.01) |
| Healthy windows | 3.2-3.9 dB | 4.6-5.5 dB | Normal; logits identical to v1 |
| White noise (5 windows) | 13.8-14.3 dB | 0.0-0.2 dB | Normal (iter1 would have flagged it B) |

- The healthy windows pass the concentration test, because the machine has resonances. They are stopped
  by the HF/LF gate, which is 6 dB away.
- **Synthetic IR/OR check:** impulse trains ringing a 3 kHz resonance, added to a healthy window.
  - At BPFO: OR at amplitudes 0.2-0.8 and Normal at 0.1.
  - At BPFI: IR at amplitudes 0.4-0.8 and Normal at 0.1-0.2.
  - iter1 and iter2 give identical results.

## Expected result on these cases
All 6 should be correct: window 0 is B and windows 1-5 are Normal (balanced accuracy 1.0). This is the
same as iter1. The change removes a false-alarm mode for transfer to other machines.

## Remaining limits
- The B-over-OR margin on the ball window is still only 0.21 logit.
- The 10 dB HF/LF gate is still absolute. Machines with strong mechanical HF sources (gear mesh, cavitation)
  will pass both gates and can raise B false alarms.
- Weak IR/OR faults that v1 misses but that carry high, resonance-shaped HF energy will be called B.
