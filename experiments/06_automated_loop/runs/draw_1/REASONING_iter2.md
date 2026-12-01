# REASONING: iter2

Analysis scripts are in `analysis2/` (a1–a4: per-band line z-scores and peak lists; run.py runs a network on
the 20 cases). Nothing from the cases is copied into the weights.

## What I observed

1. **iter1 had a hidden scale bug that made 3 of its 5 resonance bands mute.** iter1 z-scored each band's envelope
   spectrum with `nn.LayerNorm(eps=1e-5)`. The eps is added to the variance, and the variance is in raw sensor
   units². The quiet bands (6–10, 10–16 and 16–22 kHz) have a spectrum variance of about 1e-6 to 1e-8, so the
   eps took over and every z in those bands came out around 0. With a correct z-score, the 7-mil OR windows show
   BPFO at z = 7–11 in **all five** bands, and the IR windows show BPFI at z = 6–10 in 3–5 bands. iter1 only
   ever looked at bands 0–1. The bug also makes the network depend on accelerometer units (g vs m/s²) and on gain,
   which is not acceptable for moving the network to another machine.
2. **With the z-scores fixed, "max over bands" becomes too permissive.** Pure-noise bands now produce single-band
   peaks of z ≈ 3. Examples: Normal windows 0 and 3 (BPFO 3.1 and 3.2, each in one band) and B windows 11 and 14
   (BPFO 4.5 and 4.1, each in band 1 only). Ablation: the scale fix on its own, still taking the max over bands,
   gives 16/20.
3. **Real defect lines are coincident across bands, spurious ones are not.**
   - Real lines: OR-7 has BPFO in 5/5 bands. IR has BPFI in at least 3 bands. B 10 and 12 have FTF in at least 2 bands.
   - Window 15 (OR-14, the hard one) has BPFO 3.4 and 4.2 in the two bands that carry its impact energy.
   - Window 13 (B-21, iter1's OR miss) has BPFO 4.1 in band 0 only, with 1.7 elsewhere.
   - Windows 11 and 14 (B-7) have a single-band BPFO peak.

## What I changed

- **(A) Scale-invariant z-score.** Each band's envelope spectrum is divided by its own mean level before the
  LayerNorm. The spectrum becomes dimensionless with O(1) variance, so the eps no longer matters. The 1e-30 term
  only guards against a dead channel. I checked that the logits are identical for inputs scaled by 1, 9.81 and 1e-3.
- **(B) 2-out-of-K band coincidence.** Each line score (BPFI, FTF, BPFO) is now the **second-largest** z over the
  resonance bands, not the max. The physical reason: a defect impact lasts about 0.1 ms, so it is broadband and
  rings every structural resonance at the same instants. A real defect periodicity must therefore appear in at least
  two independent resonance bands. A peak in a single band is more likely narrow-band interference or a noise extreme
  (5 bands × a few candidate bins). NCOINC = 2 is the smallest value that makes this a coincidence test at all;
  I did not scan over it.
- Everything else is unchanged from iter1: TAU = 3, the resonance gate (GATE_DB = 0, GAIN = TAU/6.02 dB), B as the
  residual fault class raised by FTF, and the 1% + 1 Hz tolerance. All frequencies still come from `fault_orders()`.

## Result on the 20 cases (run): 20/20, balanced accuracy 1.00 (iter1: 0.90)

All windows 0–19 are classified correctly.
- 13 (B-21) is now correct: its BPFO line is in a single band, so its score falls to 1.7 and B wins at TAU.
- 15 (OR-14) is now correct: its BPFO score is 3.44, ahead of B at 3.00. The FTF line that iter1 picked up was in a
  single band and its coincident score is 2.3.

## Honest caveats

- **The coincidence rule was introduced after looking at these 20 windows.** The physical argument is standard
  (broadband impacts, k-of-n detection), but how well it generalises is not established by this result.
- **Window 15 margin is thin**: OR 3.44 vs B 3.00. Windows 11 and 14 are separated from OR by about 0.9–2 z units.
  Weak OR versus weak B still depends on TAU, which is a 3-sigma convention.
- **Band count matters.** If a machine has only one resonance band carrying impact energy, the 2-of-K rule could
  miss a real line. The 5-band split here is fine enough that broad resonances span at least 2 bands, but a coarser
  bank would need a different rule.
- The caveats in iter1 about the gate still apply. The gate assumes the band below 1 kHz dominates on a healthy machine.
