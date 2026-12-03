# REASONING — iteration 2

Iteration 2 of the loop. The incoming "error" (missed IR window + 5 healthy windows)
was already fixed by iteration 1 (`iter1.py`, accepted with 1.0 on these cases).
This iteration's job was to look for a *further* change with a physical explanation.
I re-measured everything the network sees and examined each candidate refinement.
**Conclusion: no further change is physically justified (see `STOP.md`); I keep the
iter1 design. No `iter2.py` is written.**

## What I observed (new measurements this iteration, `probe_iter2.py`, `probe_iter2b.py`)

All numbers are per-band *max-z inside each 1 %-of-frequency + 1 Hz tolerance window*
(the exact quantities the score uses), through the iter1/v1 feature pipeline.

1. **The fault window (win 0, 1730 rpm, 7 mil) shows the full inner-race impact-train
   harmonic series**, in the 1000–3000 Hz and 3000–6000 Hz carrier bands:

   | line | 1×BPFI | 2×BPFI | 3×BPFI |
   |---|---|---|---|
   | 1000–3000 Hz | 9.01 | 6.69 | 3.54 (at 464 Hz) |
   | 3000–6000 Hz | 9.68 | 5.73 | 2.50 (at 464 Hz) |
   | 6000–10000 Hz | 2.54 | 1.45 | 0.95 |

   - Geometric decay (ratios ≈ 0.6–0.7 per octave) — the textbook signature of a
     periodic impact train: a decaying-resonance pulse train at BPFI, whose envelope
     spectrum is a harmonic series at n·BPFI with decreasing amplitude.
   - The 1st and 2nd harmonics are both far above the 3σ declaration level; the
     current template uses exactly these two, which is why the IR logit is 7.85
     = 0.5·(9.01 + 6.69) in the 1000–3000 Hz band.
   - The lines sit ≈ 1 Hz below the nominal 1730-rpm orders (155/310/464 Hz vs
     156.1/312.3/468.4 Hz) — a nominal-rpm tag effect; the 1 %-of-frequency + 1 Hz
     windows cover this *by design*, which is why the window-max (9.01) exceeds the
     exact-grid-bin value (7.22). This also confirms the tolerance is well chosen:
     wide enough for rpm tag/geometry wobble (≥ 1 Hz here), narrow enough to keep
     distinct orders disjoint (closest two orders here are 20 Hz apart).

2. **The 5 healthy windows are clean at every bearing order.** Max window-z at all
   seven template lines is ≤ 0.44 (largest: 1×BPFO = 0.44 in win 2). Class scores:
   IR ≤ 0.33, B ≤ 0.23, OR ≤ 0.38, i.e. ≥ 2.6σ below the declaration level.

3. **The only healthy line above 3σ is identified and is not a fault signature.**
   In the 3000–6000 Hz band of *every* healthy window there is a narrow tone at
   z = 3.7–5.1, exactly at **4× shaft** (115.33 Hz at 1730 rpm, 116.67 Hz at 1750 rpm;
   peaks at bins 114/116 with ±2 Hz skirts at z ≈ 2 and ±4 Hz at z ≈ 0.4). A 4th
   shaft-order tone is a healthy drive/structure harmonic (motor electrical/4-pole
   effects, structural resonance), not an impact signature — an impact fault would put
   its energy at BPFO/BPFI/BSF and their harmonics, where all healthy windows are
   ≤ 0.44. Crucially, 4×fr = 4.000·fr vs 1×BPFO = 3.585·fr: the line is 0.415·fr
   *above* the outer-race line. I checked the window geometry over 300–3000 rpm:
   the 4×fr line stays ≥ 0.9 Hz outside every template window (worst: 0.90 Hz to the
   1×BPFO window at 300 rpm, 2.33 Hz to 2×BSF), and even if its z ≈ 2 skirt were
   admitted, the equal-weight line+harmonic rule caps that class score at
   0.5·2 + 0.5·0 = 1.0 < 3. So this tone can never cause a false alarm in the current
   design, at any realistic speed.

4. **Speed behaviour is correct.** The fault window scores 7.85 at 1730 rpm and 0.03
   at 1800 rpm (bins re-targeted by `order × rpm/60`); a single net built at 1740 rpm
   still classifies all 6 windows correctly (windows are 1730/1750, inside the 1 %
   tolerance).

## Candidate changes considered, and why each was rejected

| # | candidate | physical verdict |
|---|-----------|------------------|
| 1 | add 3×BPFI to the IR template (decaying weight) | Rejected. The 3rd harmonic is present but weak (z 2.5–3.5). Because harmonic weights are normalised to sum to 1, down-weighting the fundamental (1, 0.5, 0.25)/1.75 makes a *lone* spurious tone on the BPFI bin score 0.571·z1: at z1 = 6 it already exceeds 3, whereas the current (0.5, 0.5) rule only ties at exactly 3.0. It would therefore *lower* false-alarm safety while shrinking the correct fault margin (7.85 → ≈ 7.2) — a net loss with no error to fix. |
| 2 | require the 1×-shaft sidebands BPFI ± fr | Rejected. Measured z ≤ 0.63 in this fault: their depth is set by the spall position in the load zone and can vanish. Requiring them would re-introduce the exact v1 miss. (iter1 made the same call; re-confirmed with numbers.) |
| 3 | raise TAU above 3 | Rejected. TAU = 3 is the a-priori 3σ level (unit-free; per-line exceedance ≈ 0.13 % with O(1) inspected lines per class). No false alarm has been observed at 3σ, and healthy class scores here are ≤ 0.44, so there is no data-driven reason to move it; raising it would only increase the miss probability for small faults (1–2 mil faults plausibly score 3–4). |
| 4 | multi-band AND gate (declare IR only if >3σ in ≥ 2 carrier bands) | Rejected. Carrier-resonance excitation is band-selective: a small fault may energise a single band. The AND gate trades false-alarm safety for missed small faults — the wrong direction for this monitor. |
| 5 | template the 4×shaft healthy tone | Rejected. It is present at z 3.7–5.1 in all 5 *healthy* windows: templating it would turn a healthy signature into an alarm. (Documented as the one z>3 healthy feature so a later reader does not re-derive it.) |
| 6 | shrink the bin tolerance below 1 % + 1 Hz | Rejected. The fault lines sit ≈ 1 Hz off the nominal orders (item 1); the current window is the minimal one that covers rpm-tag wobble while keeping distinct orders (≥ 20 Hz apart here) disjoint. |

Each of these would be a re-weighting of the same confirmed lines or a move of the
a-priori threshold — i.e. tuning against 1 fault + 5 healthy windows, which the rules
prohibit and the physics does not ask for.

## Expected result on the 6 cases (design unchanged = iter1, re-verified today)

| win | true | expected | measured logits N / IR / B / OR | pred |
|-----|------|----------|----------------------------------|------|
| 0 | IR | IR | 3.00 / **7.85** / 0.32 / 0.43 | IR ✓ |
| 1 | Normal | Normal | 3.00 / 0.33 / 0.09 / 0.34 | Normal ✓ |
| 2 | Normal | Normal | 3.00 / 0.19 / 0.20 / 0.38 | Normal ✓ |
| 3 | Normal | Normal | 3.00 / 0.09 / 0.16 / 0.34 | Normal ✓ |
| 4 | Normal | Normal | 3.00 / 0.19 / 0.23 / 0.13 | Normal ✓ |
| 5 | Normal | Normal | 3.00 / 0.13 / 0.02 / 0.08 | Normal ✓ |

**Expectation: 6/6** (re-confirmed by running the network this iteration: 6/6, and
the Normal/B/OR logits remain bit-identical to v1, so ball/outer-race behaviour is
preserved by construction).

## Files

- `STOP.md` — why no further change is made in this iteration.
- `probe_iter2.py`, `probe_iter2b.py` — measurement tools used above (analysis only;
  nothing from these measurements enters any weight).
