# STOP (iteration 2)

I found no further change with a physical explanation, so I am not writing iter2.py. iter1.py stays the best network.

## What I checked
- Re-analysed the 6 windows (phase A, 1 s, 3200 samples). The spectrum around the 60 Hz fundamental is noise-dominated.
  The floor is about -40 to -45 dB. Healthy windows show broad humps of -36 to -40 dB at 3 to 9 Hz from f.
  The BRB window (case 0) shows the same kind of structure at the same level (-34 to -37 dB).
- The ±2.38 Hz lines at 0.960 f and 1.040 f appear in 5 of 6 windows, healthy ones included. They are the fundamental's
  window skirt, not slip sidebands, so they carry no BRB information.
- Hilbert AM and PM demodulation: the strongest modulation peak at 1.5 to 10 Hz is 0.7 to 2 % in both classes. The peak
  frequency is arbitrary, and the BRB value (AM 0.0197) is inside the healthy range (0.007 to 0.017 AM, up to 0.023 PM).
  Modulation rms is set by broadband noise (0.14 to 0.23).
- The 2f harmonic is 4 dB higher in the BRB window than in the two healthy 50 % load windows. That is one example,
  and 2f is not a rotor-bar signature (it is saturation and supply). Using it would be fitting to the case.
- The BRB sidebands (1 -+ 2s)f at 50 % load (s about 0.02, 2sf about 2.4 Hz) lie inside the 3.7 Hz resolution limit of a
  1 s Kaiser window. They are not separable from the fundamental in this window length with the available SNR.

## Why stopping
Any threshold or feature that separates the BRB window from the 5 healthy ones would be chosen from a single positive
example with a margin below the spread of the healthy windows. That is overfitting, not physics. A real fix needs more
BRB examples, longer windows, or load information (the slip), none of which is available here.
Expected result of iter1.py unchanged: 5 healthy correct, BRB missed (balanced accuracy 0.5).
