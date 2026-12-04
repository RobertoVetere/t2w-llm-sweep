# iter2 reasoning

## Observed
- iter1 gets 6/6 (case 0 -> B, cases 1-5 Normal). Best-band scores [IR, B, OR, CAGE]: case 0 = [0.99, 2.55, 8.46, 5.93]; healthy cases peak at 2.6 (null mean ~2).
- Weakness found by reading iter1: OR logit = sOR - sCAGE subtracts the *whole* cage score, including its noise-floor part (~2 on healthy windows). A genuine outer-race line of z~5 would drop to ~3 < TAU=3.5 and be missed, i.e. iter1 could lose the OR class (no OR examples exist, so this is reasoning only).
- Synthetic check (impulse trains, not used in any weight): iter1 logic already gave IR/OR/B correctly at 200-2000 rpm, except a weak B at 200 rpm (3.2 vs 3.5), unchanged here.

## Change (one)
OR logit = sOR - relu(sCAGE - NULL_Z), NULL_Z = 2.0 (noise floor of the max-over-5-bands-and-slots z-score, measured null mean ~2). Physical argument: BPFO = NB*FTF; BPFO energy accompanied by *significant* cage modulation is a roller passing the outer race, but cage evidence at noise level says nothing, so it must not discount an OR line. Everything else (frequencies from fault_orders(), TAU=3.5, templates, cage-based B) is unchanged. No fitting; NULL_Z is a stated noise-floor constant.

## Expected on the cases (verified by running)
- case 0: logits [3.5, 0.99, 5.93, 4.53] -> B (OR line 8.46 is discounted by the strong cage 5.93, 4.53 < 5.93).
- cases 1-5: max fault logit 2.58 < 3.5 -> Normal. Expect 6/6.
- Synthetic OR now 6-15 at 200-2000 rpm (vs before reduced by ~2); IR, B, Normal unchanged.
Caveat: margin on healthy case 5 is ~0.9; case 5 OR is now 2.58 (was 1.61) but still below TAU.
