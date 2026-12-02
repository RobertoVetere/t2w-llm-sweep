# REASONING iter1

Observed: in the IR window the envelope-spectrum z at BPFI is 3.9 (1-3 kHz) and 4.8 (3-6 kHz); in the 5 healthy windows
it is <= 0.4 in every band. v1 had no IR detector, so the window fell to Normal (logit 3.0 vs B 0.94).
Also seen: 1x/2x shaft and BSF bins are high in the IR window, but they are not IR-specific (unbalance, misalignment), so not used.

Changed: added an IR template, same architecture and recipe as B/OR: bins at BPFI (weight 1) and 2xBPFI (weight 0.5),
both from fault_orders() times shaft speed; harmonic-weighted mean, max over bands, IR logit = score, Normal = TAU = 3 (a-priori).
B and OR templates, filters, thresholds are untouched, so their behaviour is preserved (BPFI, 5.4x, does not overlap
their bins). Only change to B/OR logits: none (identical computation).

Expected on these cases: IR window -> IR (logit 3.8 vs Normal 3.0, margin small-ish); 5 healthy -> Normal (IR logit <= 0.33).
Result obtained by running: 6/6 correct. B and OR unverified (no examples), preserved by construction.
Caveat: margin on the IR window is 0.8 z; no tuning to it was done (weights chosen a priori).
