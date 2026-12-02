# REASONING iter1

Observed: v1's OR logit is a constant -10. In the OR window the envelope spectrum (report_v1) has z of 10.7 and 11.5 at BPFO in the 1-3 kHz and 3-6 kHz bands, and 4-6.5 at 2xBPFO. The 5 normal windows have z of about 0.1-0.2 at BPFO and 2xBPFO. The signal is there; v1 just had no template reading it.

Changed: I added an "OR" template to the existing envelope-spectrum pipeline: BPFO (weight 1) and 2xBPFO (weight 1), with frequencies taken from fault_orders(). I left out shaft-rate sidebands because the outer race is stationary relative to the load, so its impacts are not amplitude-modulated at shaft rate (unlike IR). The score is the weighted mean z, as for IR and B. The OR logit is now that score, with the same Normal threshold TAU=3 as the other classes. No new thresholds were introduced. IR and B templates, filters and weights are unchanged, so their behaviour is preserved (their logits are identical to v1's on the 6 windows).

Result on the cases: the OR window gets OR logit 8.67 against Normal 3.0, so it is classified OR. The normal windows get OR logits of 0.15-0.32, so they stay Normal. I expect 6/6 correct. The OR 2xBPFO line also does not overlap IR/B template lines at these speeds. The risk is other machines where 2xBPFO falls near a template line of another class; the 1% + 1 Hz tolerance is unchanged.
