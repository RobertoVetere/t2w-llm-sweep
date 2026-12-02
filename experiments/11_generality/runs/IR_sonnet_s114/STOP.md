# STOP (iter2)

No `iter2.py` written. Reasons:

1. There is no remaining error. report_iter1.md shows iter1 classifies all 6 cases correctly
   (IR window: IR logit 6.35 vs Normal 3.0; healthy windows: IR logit 0.13-0.46, B/OR logits unchanged from v1).
2. Margins are large on both sides: IR is 3.35 above the Normal threshold, and healthy windows are 2.5 or more below it.
   The healthy windows give no sign of a nearly-triggered false alarm.
3. Any further change could not be tied to evidence. The only IR example is already matched, and there are no B or OR examples.
   Tweaking the sideband set, weights or TAU would be fitting a single window, and iter1 already carries that risk
   (the -2..+1 sideband span was chosen by inspecting that window).
   Changes for other machines or faults (e.g. adding BPFI harmonics, or load-dependent sideband widths) would be speculation without data.
4. B and OR paths remain identical to v1, which preserves v1's no-false-alarm behaviour on those classes.

Recommendation: keep iter1.py as the current model. Revisit when new misclassified windows (especially IR at other loads or B/OR faults) arrive.
