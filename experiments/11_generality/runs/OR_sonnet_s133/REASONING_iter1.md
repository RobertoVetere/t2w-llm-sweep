# REASONING iter1

Observed: v1 OR logit is constant -10. In the OR window the v1 envelope-spectrum z-score at BPFO is 4.9 (1-3 kHz) and 4.6 (3-6 kHz); 2xBPFO is weak (0.3 / 1.5). In the 5 healthy windows BPFO z is <= 0.5 in every band. (1x/2x shaft are also high in the OR window, but healthy windows reach 1.4 at 1x, so shaft lines are not a safe discriminator and are not used.)

Changed: added an OR detector reusing the v1 pipeline (filter bank -> envelope -> Fourier -> z-score). Slots: BPFO (weight 0.8) and 2xBPFO (0.2), orders from `fault_orders()`, same 1%+1 Hz bin tolerance and max-pool as IR/B, best band via max. Weights sum to 1, so the score is in z units. OR logit = score with bias 0, competing with Normal = TAU = 3 (the same a-priori threshold as IR/B). Rationale: a fixed-zone outer-race defect gives impacts at BPFO with no shaft sidebands (unlike IR); the fundamental dominates, harmonics only support. IR and B logits are computed exactly as in v1 (verified identical), so their behaviour is preserved; false alarms only possible if BPFO z > ~3 in healthy data (max seen 0.5 / OR score 0.44).

Expected: OR window -> OR (logit 3.99 vs 3.00); 5 Normal -> Normal (OR score 0.1-0.44). Margin on the OR case is thin (about 1.0 over TAU), as only one fault example exists.
