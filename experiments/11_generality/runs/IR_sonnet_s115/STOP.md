# STOP (iter2)

iter1 already classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00; IR window logits
3.00/6.44/1.15/0.38, healthy windows IR logit 1.48-1.82 < Normal 3.00).

No remaining error exists on these cases, and no physically motivated change is left to make:
- Any further tweak (e.g. changing R0, GAIN or the harmonic weights) could only be justified by the 6 cases
  themselves, which is the tuning-on-cases the rules forbid.
- Adding more IR harmonics or sidebands (shaft-speed sidebands around BPFI) is physically valid for loaded
  bearings, but there is no evidence here that it is needed, and it would raise the false-alarm risk on
  other machines. The B and OR paths cannot be checked (no examples), so they are left unchanged.
- Known residual risk, not fixable without more data: the IR margin (6.44 vs 3.00) comes from a single
  IR window, and healthy peak/median reached ~2.6, so R0=5 sits between the two by a factor of about 2.

Recommendation: keep iter1 as the deployed network; revisit when new IR/B/OR errors arrive.
