# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (balanced accuracy 1.00, checker status "accepted"). I looked
for a further change with a physical explanation and found none that the evidence supports. So I am not
writing `iter2.py`; iter1 stays the current network.

## What I checked (scripts in `analysis/a3.py`, `analysis/a4.py`)

1. **Making the impulsiveness branch reject one-off knocks**, which was the main risk listed in iter1.
   The idea: compute kurtosis in sub-windows and take the median or minimum, so that only *repeated* impacts count.
   - Ball window, median kurtosis over 4 sub-windows: 3.2 / 3.7 / 2.5 / 4.4 (bands 1-3, 3-6, 6-10, 10-16 kHz).
     With 8 sub-windows: 3.8 / 3.7 / 2.5 / 4.2. These are at the healthy level (healthy windows: 1.7 to 3.5).
   - In time, the 10 ms RMS of the ball window stays at about 1x its median for the first ~300 ms. The high
     kurtosis comes from only **3 large impacts**, at 322, 412 and 488 ms. The gaps between them (90 and 76 ms)
     are close to the cage period 1/(FTF*fr) = 86 ms.
   - Physics: a spalled ball only strikes hard when the cage brings it through the load zone (once per cage
     revolution) *and* its spin axis puts the spall on the contact path. Strong ball impacts are therefore
     sparse and intermittent by nature. A "must repeat across the window" requirement throws away exactly the
     evidence that detects this fault, so the change would be physically wrong for ball faults. I rejected it.
   - With only 3 events, an FTF-spacing detector cannot be built either. In the envelope spectrum,
     z(FTF) is only 1.3 to 1.4, which is far too weak to use as a confirmation line.

2. **Making IR/OR preservation exact.** Today the gate preserves v1's IR/OR decisions except when
   TAU < s_race < TAU + 0.09. Moving the start of the gate down to TAU - M_IMP would make preservation exact.
   But the ball window's highest race score is 1.99 against a gate start of 2.00, so the outcome would depend on
   a 0.01 margin. That is tuning to the edge, not physics. I rejected it.

3. **Requiring impulsiveness in at least two resonance bands** (a true impact is broadband, so a single-band
   artefact would be rejected). The ball window passes either way (second-highest band kurtosis is 16.0).
   But early, small faults often ring only the highest structural resonance, so this rule trades one risk for
   another. These cases contain nothing that decides the trade-off, so I left it out.

## Expected result
iter1 stays as is: 6/6 correct (window 0 B with logits 3.00 / 1.76 / 4.00 / 1.99; windows 1-5 Normal with
B logit 2.00, a clear 1-unit margin below Normal).

## Note for future iterations
Sub-window kurtosis is a poor detector for ball faults, because ball impacts are intermittent at the cage period.
Better evidence that would justify a further change: a healthy window that contains a one-off shock, or an IR or OR
fault that has a sub-threshold envelope line but high kurtosis.
