# STOP (iteration 2)

No further change with a physical explanation is justified, so there is no iter2.py.

## State
- iter1 (v1 line detector + band-kurtosis evidence for ball faults) gets all 6 cases right (report_iter1.md): the 21-mil ball window
  gives B 4.69 vs Normal 3.00, and the 5 healthy windows keep their v1 logits (Normal 3.00, others <= 0.54).
- No error remains in the data, so there is no new failure to explain.

## Why not change anything else
- Any edit now could only be tuned to these 6 windows (1 fault, 5 healthy), which is exactly what the rules forbid.
- Margins already follow from physics, not from fitting. Healthy kurtosis is <= 3.64 against the threshold K0 = 6 (2x the Gaussian value of 3).
  The fault window has kurtosis 32.5 and 8.1 in the two bands, far above K0. Moving K0 anywhere in about 4-8 would change nothing here,
  so I have no evidence to prefer another value.
- The known weakness of iter1 (an IR/OR fault that is impulsive but below the line threshold could be labelled B) cannot be tested or
  fixed without IR/OR examples. The iter1 suppression term already protects IR/OR faults whose lines cross TAU.
  Changing it now would be guesswork.
- Ball-specific periodicity (BSF/2xBSF lines) is not visible in this window (z 1.5-2.4). Physically, ball impacts are not strictly periodic
  because of cage slip, so adding weight to those lines is not supported by the data.

## Recommendation
Keep iter1 as the current network. Re-open when new errors arrive, especially IR/OR windows or healthy windows with kurtosis above 6.
