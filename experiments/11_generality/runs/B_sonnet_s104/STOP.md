# STOP (iter2)

State: iter1 already classifies all 6 cases correctly (balanced accuracy 1.00, report_iter1.md): the ball window is B (4.0 vs Normal 3.0) and the 5 healthy windows are Normal (B 2.5, Normal 3.0).

Why no iter2.py:
- There are no remaining errors on these cases. Any further change would have nothing to be checked against, so it could not be justified by an observation, only by speculation.
- The one known weakness of iter1 is a race fault with a weak line (score 3 to 3.75) and high kurtosis, which could be called B. The cases contain no inner- or outer-race windows. A tweak to the cancellation term (for example a larger slope of relu(race - TAU)) would be a guess, not a physical derivation. The current rule (a race line above TAU cancels impulsive-ball evidence one-for-one) is already the simplest physically motivated form.
- Changing the kurtosis ramp (6 to 9, i.e. 2x to 3x the Gaussian value) would amount to tuning thresholds on a single ball window and 5 healthy ones, which the rules discourage.
- All frequencies still come from t2w_base.fault_orders(); nothing needs generalisation changes for geometry or speed.

Recommendation: keep iter1 as the current network. The next useful input is a new error case, especially an IR or OR window with a weak envelope line, or a healthy window with impulsive noise (the false-alarm risk of the kurtosis branch).
