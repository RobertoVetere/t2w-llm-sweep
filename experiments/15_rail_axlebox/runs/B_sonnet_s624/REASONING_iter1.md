# iter1 reasoning

Observed: case 0 (500 rpm, roller fault) has strong envelope lines at 0.42x (= FTF 0.412x) and 0.84x (= 2 FTF) in the
3-6 kHz band (about 10x and 6x the median of the envelope spectrum; healthy boxes <= 3x). v1 cannot see them: its chunks are
0.5 s (2 Hz resolution), its envelope grid starts at 5 Hz (FTF = 3.4 Hz here), and it only looks for BSF lines. There is
also a line near BPFO in 6-10 kHz (11x) that I did not use (v1 sees no OR evidence on it; left for later).

Change: v1 is kept as is. Added a cage-modulation branch over the whole 4 s window (0.25 Hz resolution): band-pass 3-16 kHz
(3 bands, same filters as v1) -> |.| -> avgpool -> Fourier projections (Hann, no DC) -> modulus -> ratio of the FTF and
2 FTF lines to the median of the 2-100 Hz envelope spectrum -> mean of the two -> max over bands. Physics: a defective
roller is carried by the cage and hits only in the load zone, once per cage revolution, so impacts are modulated at FTF.
OR defects are fixed (no modulation), IR ones are modulated by shaft speed, so these classes do not excite this feature.
Logit B = max(v1 B, TAU + 0.5 (S - 5)); S0 = 5 is above the noise-floor maximum (2-3x median); bands under 3 kHz are
excluded because structural resonances give FTF-like lines even on healthy boxes (seen in cases 1 and 3). All frequencies
come from fault_orders(); window and tolerances scale with rpm (3 % + one bin).

Result on cases: S = 7.1 for case 0 (B logit 4.06 > Normal 3.0), healthy cases 1.6-2.3 (B logit < 1.7). Expected: all 6 correct.
IR/OR behaviour is unchanged (v1 logits passed through). Caveats: at low rpm (200) FTF = 1.4 Hz and only ~5 cycles fit in 4 s;
strong IR faults with FTF-spaced sidebands could raise B; the threshold rests on a single positive example.
