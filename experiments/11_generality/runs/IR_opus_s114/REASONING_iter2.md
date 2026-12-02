# REASONING iter2

## Observed
iter1 gets all 6 right, but the IR margin is thin: IR logit 3.69 vs Normal 3.00 (0.69 z).
Analysis scripts: `tools/an2.py`, `tools/an3.py` (z-scores per slot and per IR-related line).
- IR window, envelope z by line (band 1-3 kHz / 3-6 kHz):
  BPFI 3.7 / 4.0, BPFI-fr 3.7 / 2.3, BPFI+fr 1.6 / 1.3, BPFI-3fr 4.3 / 4.4 (on top of BSF, unusable),
  2xBPFI 0.7 / 1.0, **1x shaft 5.8 / 4.4**, 2x 3.9 / 2.2.
  In the 3-6 kHz band the carrier is strong but the n=1 sidebands are weak, so the 2-line mean
  drops to 3.16 there; the 1-3 kHz band (3.69) is what carries iter1.
- Healthy windows: every IR-related line z <= 0.6; envelope 1x z <= 1.3; the only strong healthy
  line is ~4x shaft in the 3-6 kHz band (z up to 5), not used by any template.
- The strongest IR evidence, envelope 1x, was deliberately left out in iter1.

## Changed (IR row only)
Added the envelope 1x line as a third, secondary IR slot (weight 0.5, `W_MOD`):
IR = (z_BPFI + max(z_BPFI-fr, z_BPFI+fr) + 0.5 z_1x) / 2.5, still compared to the a-priori TAU = 3.

Physical argument: the IR envelope is a(t) * (impulse train at BPFI), with a(t) the load-zone gain
of the rotating defect, periodic at fr. Its spectrum is the BPFI comb convolved with A(f): lines at
n BPFI +- m fr. The envelope 1x is the n=0, m=1 member of that same family, i.e. the modulation itself.
It is not the unbalance 1x (a low-frequency sinusoid outside the >= 1 kHz demodulated bands, which does
not modulate them); an OR defect is stationary (no fr modulation) and a ball defect is modulated at
FTF, so this line discriminates IR from B/OR. Other mechanisms (looseness, rubbing) can modulate the
resonance at fr, hence the secondary weight: alone the line would need z >= 15 to fire IR, so it can
only support BPFI evidence. 2x, 3x... are not used (load-zone-shape dependent; 2x = misalignment).
The 1x line is checked at construction against the B/OR template lines, BSF, 3xBSF and FTF with the same
conservative overlap test as iter1, so another geometry drops it automatically if it would collide.
Nothing else changed: B and OR logits are identical to v1 (checked on the 6 cases and on random inputs
at 1730/1750/1772/1797 rpm).

Synthetic checks (`tools/synth2.py`, iter1 in brackets): pure OR train IR 0.12 (0.12); FTF-modulated
ball train IR 1.31 (1.71) -- lower leakage; fr-modulated IR train IR 5.98 (5.67); large unbalance 1x
sinusoid IR 0.18; resonance noise fully AM'd at fr (looseness-like) IR 0.89 -- below TAU.

## Expected on these cases
All 6 correct (balanced accuracy 1.0):
- IR window: IR 4.12 > Normal 3.00 (B 1.30, OR 0.10); margin 1.12 instead of 0.69.
- Healthy windows: IR 0.23-0.39, Normal wins with margin > 2.6.
Caveat: the 1x line raises IR sensitivity for faults dominated by load-zone modulation (large IR
spalls), but BPFI evidence is still required; a machine with strong fr-modulated looseness plus a
coincident line at BPFI could now cross TAU more easily than in iter1.
