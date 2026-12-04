# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (case 0 -> B, cases 1-5 -> Normal; report_iter1.md, balanced accuracy 1.00).
I looked for a further change with a physical explanation and found none that the data supports.

## What I checked (an6.py, per band, 4 s window, line/median of the envelope spectrum)
- Case 0, 6-10 kHz band: BPFO line 11.4x. Sidebands BPFO+-FTF: 2.2x and 1.1x. Shaft sidebands BPFO+-1x: 2.6x and 2.9x.
  Healthy windows show the same sideband level (1.0-3.0x) at BPFO+-FTF and BPFO+-1x in every band.
  So the roller-vs-outer-race discriminator in iter1 (modulation at FTF, r ~0.19) is at noise level.
  Case 0 gets B only because wB >= 0.5 lets the BPFO train feed B; this is a weak, honest-caveat decision, not a measured one.
- There is one B example and no OR example. Any rule that moves the B/OR split (a different wB floor, or reading the train as OR)
  could only be justified by this single case or by a prior with no data behind it. That would be tuning to the case, which the rules forbid.
  An OR-default reading would turn case 0 back into a wrong answer; a B-default reading would make real outer-race faults wrong.
  The ambiguity is physical (a BPFO train alone does not separate the two), not a flaw in the filter chain.
- Normal margin: healthy single-line maxima <= 3.7 vs TAU 4.5, and case 0 line 11.4 (mean over 3 harmonics ~8). The margin is adequate, and moving TAU would again be tuning.
- Other machine (200-2000 rpm): masks, noise reference and tolerances scale with rpm and fault_orders(); nothing further to fix by reasoning.

## Recommended next step (data, not reasoning)
Collect labelled roller and outer-race windows of this axlebox (or a check of the fault's load-zone modulation on more B windows)
so the B/OR split can be set from a measured sideband statistic.
No iter2.py is written; iter1.py remains the network.
