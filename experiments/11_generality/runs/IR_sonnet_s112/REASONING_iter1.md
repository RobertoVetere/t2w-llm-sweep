# REASONING iter1

Observed (report_v1 + my own envelope-spectrum analysis): v1 IR logit is constant -10. In the IR window the envelope
spectrum z-score is 3.8 (1000-3000 Hz) and 4.8 (3000-6000 Hz) at BPFI, and 3.8 at 2xBPFI (band 1000-3000); in the 5
healthy windows z at BPFI/2xBPFI is within +-0.4 (nearly zero) in all bands. B/OR logits of the IR window are ~1, below TAU.

Change: restored an IR template using the same machinery as B/OR: gather bins around BPFI (weight 1) and 2xBPFI
(weight 0.5), weighted mean, max over bands, logit = score (same unit as B/OR), IR bias 0 (was -10). Orders come from
fault_orders() (bpfi). BPFI/2xBPFI do not overlap the B/OR template lines, so B and OR rows/behaviour are unchanged
(their weights, slots and logits are identical to v1; verified B/OR logits equal v1 on all 6 windows). Normal logit
stays the a-priori threshold TAU=3 (unchanged). No data-fitted numbers: the 1.0/0.5 weights are physical (fundamental
vs decaying harmonic).

Expected: IR window -> IR (3.8 vs Normal 3.0; thin margin), 5 healthy -> Normal (IR logit <0.4). Expected 6/6.
Risk: margin of 0.8 on the IR case is small; shaft-speed sidebands (BPFI +- 1x, typical of IR in the load zone) could be added later for more evidence.
