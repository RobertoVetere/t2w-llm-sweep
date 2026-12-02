# REASONING — iteration 2

## What I observed
- iter1 (v1 + IR template `[(BPFI, 1.0), (2xBPFI, 0.5)]`) already gets all 6 cases right
  (`report_iter1.md`): IR window 8.36 vs Normal 3.00; healthy windows' fault scores <= 0.38.
  The cases do not motivate any further change to the detection logic, and adding things
  without evidence (e.g. BPFI +/- 1x sidebands, which are absent in the observed IR window)
  would only add false-alarm paths.
- I found a real problem for the stated goal of moving the network to other machines by
  changing only geometry and speed: **iter1 (and v1) crash at construction** when any template
  harmonic falls outside the envelope-spectrum grid FGRID = 5-600 Hz. The bin index for that
  harmonic is empty, and `idx[-1]` raises IndexError. With this geometry:
  - 2xBPFI (10.83x) leaves the grid above ~3290 rpm, so a normal 2-pole motor at 3600 rpm crashes;
  - 4xBSF (9.43x) leaves it above ~3780 rpm;
  - BSF, BPFO and the other harmonics fall below 5 Hz at very slow shafts (below about 130 rpm).
  I checked this: `iter1.Net(3600)` and `iter1.Net(100)` both raise IndexError.

## What I changed (`iter2.py`)
A single change to how the slots are built. The filters, envelope, Fourier, z-score,
templates, weights, head and TAU are all the same as in iter1.
- A template harmonic is used only if its whole tolerance window `f0 +/- (1 % f0 + 1 Hz)` lies
  inside FGRID. The physical reason: the envelope is sampled at 1500 Hz and analysed only up to
  600 Hz, so a line above that is not observable by this network. Near 0 Hz the line merges
  with the removed DC and the window leakage.
- The remaining harmonic weights of the class are renormalised. This is the same weighted mean
  as before, taken over the harmonics that can actually be seen.
- A class with no observable harmonic gets score 0. That means "no evidence": its logit is 0,
  below Normal = TAU = 3, so the network cannot raise a false alarm from an unobservable class.
- If nothing is observable at all, one dummy slot with zero weight keeps the shapes valid.

On the cases' machine (1730-1797 rpm) every harmonic is inside the grid. The network is
therefore weight-for-weight identical to iter1, and I checked that the outputs are bit-identical
on all 6 windows.

## Checks (separate script `test2.py`; synthetic signals, not cases, nothing tuned)
- The network now builds and runs at 60, 100, 300, 600, 1730, 1797, 3000, 3600 and 6000 rpm.
- Synthetic test signals: an impact train at BPFI (with 1x amplitude modulation), at 2xBSF or
  at BPFO, exciting a 4 kHz resonance, plus noise. Each was classified correctly as IR, B or OR
  at every speed from 600 to 6000 rpm. Pure noise was classified Normal.
- What an OR fault leaks into the IR score (through 3xBPFO, which is close to 2xBPFI) stayed
  at or below 1.6, well under TAU = 3. This confirms that the 0.5 weight from iter1 protects OR.

## Expected result on these cases
| # | true | logits N/IR/B/OR | predicted |
|---|---|---|---|
| 0 | IR | 3.00 / 8.36 / 0.32 / 0.43 | IR |
| 1 | Normal | 3.00 / 0.33 / 0.09 / 0.34 | Normal |
| 2 | Normal | 3.00 / 0.16 / 0.20 / 0.38 | Normal |
| 3 | Normal | 3.00 / 0.08 / 0.16 / 0.34 | Normal |
| 4 | Normal | 3.00 / 0.21 / 0.23 / 0.13 | Normal |
| 5 | Normal | 3.00 / 0.11 / 0.02 / 0.08 | Normal |

6/6 correct (balanced accuracy 1.0), no false alarms, and v1's B/OR behaviour is unchanged here.
After this, I see no further change on these cases that has a physical justification. Unless a
new failure appears, the next iteration should probably be a STOP.
