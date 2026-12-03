# iter1 reasoning

Observed: case 0 (roller fault, 500 rpm) has no line at BSF/2xBSF in v1's band (the v1 B score is weak); its envelope
spectrum shows a dominant line at 3.5 Hz = 0.42 x shaft = FTF (cage frequency), 8.6x median, in every band >= 3 kHz
(peak/median 12, 6.6, 4.8, 4.0 for 3-6, 6-10, 10-16, 16-22 kHz). v1 cannot see it: its envelope grid starts at 5 Hz,
and 0.5 s chunks have 2 Hz resolution. Physically, a defective roller passes the load zone once per cage revolution,
so the impact train is modulated at FTF. Healthy windows: ratio <= 1.7 in those bands (1-3 kHz sometimes up to 9, from
structure/1x content, so that band is excluded).

Change: v1 is kept unchanged (IR/OR/BSF behaviour preserved). A new branch works on the full 4 s window (0.25 Hz
resolution): 3 bandpass bands (3-16 kHz), rectify, lowpass/decimate, Fourier projection, peak near FTF (from
fault_orders, +-3 %) divided by the median of the envelope spectrum (0.5 Hz .. 12 orders); median over bands (a true fault excites
all resonances). If s > 4 (non-random level; healthy max 1.3) the B logit becomes max(v1 B, 3 + (s-4)), overtaking Normal (3).
IR/OR logits are untouched, so they can only be beaten by B when their own scores are lower.

Result on the 6 cases: case 0 -> B (logit 5.53, s = 6.5); cases 1-5 -> Normal (s = 0.45-1.3). Expect 6/6.
Risk: untested on IR/OR; IR/OR faults with cage-modulated sidebands may raise s but v1's own IR/OR scores are kept.

Limitation: t2w_base v1 itself cannot be built above ~1500 rpm (its 600 Hz grid misses 3xBPFI); my cage branch builds and runs at 2000 rpm. Untouched here.
