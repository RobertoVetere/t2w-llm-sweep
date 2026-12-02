# REASONING iter1

Observed: v1 has no IR template. In the IR window the envelope spectrum shows a strong line at BPFI (z 9.0 in 1-3 kHz, 9.4 in 3-6 kHz) and at 2xBPFI (z 6.7 and 5.7 in the same bands). 3xBPFI is weaker (1.6 to 3.6). The 5 healthy windows have z about 0.0 to 0.4 at BPFI and 2xBPFI in all bands.

Changed: added an IR template, [BPFI, 2xBPFI] with equal weights, with frequencies taken from fault_orders(). Everything else is identical to v1: the same filters, envelope, Fourier stage, per-band z-score, bin selection, and Normal logit fixed at TAU=3. The IR logit goes from a constant -10 to the weighted mean harmonic z, the same form as the B and OR logits. 3xBPFI is left out because it is weak and can fall outside the 600 Hz envelope grid at higher speeds. BPFI is more than 10% away from the B and OR lines, so the new slots do not share bins with them.

The B and OR slots, weights and scores are unchanged. Their logits on these cases are bit-identical to v1, so v1's behaviour on those classes is preserved.

Expected: the IR window gets IR logit about 7.9 against Normal 3, so IR is correct. The 5 healthy windows get IR logit 0.1 to 0.3 and stay Normal. I expect 6/6. No parameter was fitted. The only choices were the template harmonics, picked from physics, and I reused the threshold of 3 from v1.
