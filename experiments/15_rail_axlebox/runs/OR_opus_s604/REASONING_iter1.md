# Iteration 1 — reasoning

## What I observed

1. **The fault is plainly visible.** Case 0 (OR, 500 rpm, fr = 8.33 Hz, BPFO = 6.185 orders = 51.5 Hz) has a
   full-window (4 s) envelope spectrum with a line at 6.15 orders that is about 35x the median in the 0.5–2 kHz band
   and 32x in 1–3 kHz. It also has 2x BPFO (12.30 orders, about 18x) and 3x BPFO (18.48 orders, about 12–15x). The
   series sits about 0.6 % below the kinematic BPFO, which is normal roller slip. The energy is in the low
   resonances (0.5–5 kHz). Above 5 kHz it is not visible. The five healthy windows peak at about 2–3x median at
   BPFO in every band.
2. **Why v1 missed it: a units bug, not a physics bug.** v1 z-scores the envelope spectrum with
   `nn.LayerNorm`, whose default `eps = 1e-5` is added to the variance. That sets a std floor of 3e-3. The axlebox
   signals (std about 4e-3) give envelope-spectrum stds of only 1e-5 to 2e-4, so eps dominates the denominator. Every
   z-score collapses towards 0, and OR reaches 0.53 against TAU = 3. Multiplying the input by 100 makes v1 output OR
   = 7.3 on case 0 while the healthy cases stay Normal. So v1 was quietly gain-dependent. It worked on the motor data
   only because those signals were about 100x larger.
3. **Secondary weaknesses for this application.**
   - 0.5 s chunks give 2 Hz resolution, which is about 4 shaft turns at 500 rpm and fewer than 2 at 200 rpm. At
     low axle speed, BPFO and 6x shaft are 1.5 Hz apart at 500 rpm and 0.6 Hz apart at 200 rpm, so they cannot be
     separated.
   - The 1500 Hz envelope rate puts 3x BPFI above Nyquist from about 1700 rpm.
   - The healthy windows are very impulsive (kurtosis 4–68, from rail joints and track shocks). They also show
     shaft-order lines (1x at up to 7x median), probably from wheel out-of-roundness. Neither should count as
     bearing evidence.

## What I changed (`iter1.py`)

| Change | Physical reason |
|---|---|
| Normalisation is now a **ratio to the local median** of the envelope spectrum (median of 64 bins within ±25 % of the line, excluding the line's own window). The old fixed-eps LayerNorm is gone. | The decision becomes independent of sensor gain and units. A median floor ignores the few other lines nearby. |
| The **whole 4 s window** is analysed coherently (Hann, rFFT, 0.25 Hz bins) instead of averaging the logits of eight 0.5 s chunks. | It gives 8x finer resolution, which low axle speeds need. A periodic line gains about 8x in power over broadband noise. |
| A **quadrature (cos/sin) filter pair** per band gives envelope = sqrt(I²+Q²). This replaces the ±h ReLU rectifier. | The analytic-signal envelope has no 2·fc rectification ripple to alias into the envelope band. |
| Envelope rate is **3000 Hz** (POOL 16). | 3x BPFI at 2000 rpm (about 880 Hz) stays below Nyquist. |
| **Slip window** is ±(2 % · f0 + 1 bin). | 1–2 % rolling-element slip is the textbook range. The window scales with speed, so the same rule works from 200 to 2000 rpm. |
| **Shaft-order guard**: bins within ±max(1 bin, 0.3 % · k·fr) of integer shaft orders are not used as bearing evidence. If the guard would empty a slot, the slot keeps its nearest bin. | Integer shaft orders come from wheels, unbalance and misalignment, not from the bearing. For example, BPFI+1 = 9.81 orders has a ±2 % window that reaches 10x. |
| **TAU = 4** (in "x median" units). | A noise-only bin is about Rayleigh, so P(bin > k·median) = 2^(−k²). A slot is the max of about 10 bins, so P(slot > 4) ≈ 1.5e-4. A class score is the mean of 2–4 slots, which makes false alarms much rarer still. |
| Templates are the same as v1 (IR: BPFI, 3·BPFI, BPFI±1; B: 2·BSF, 4·BSF, BSF; OR: BPFO, 2·BPFO), all from `fault_orders()`. Scores are the weighted mean of the slot ratios, then the max over bands. | I tried adding 3·BPFO and removed it. 3·BPFO − (2·BPFI + 1) = NB/2·(1 − 5r) − 1 ≈ 0 for this geometry, so on a synthetic IR fault the OR score rose to about 10. v1's rule that harmonics must not overlap is kept. |

Nothing was fitted. The only numbers chosen by judgement are SLIP, FLOOR_REL, the shaft guard and TAU, each
justified in a comment. The 6 cases were used only for diagnosis (the eps bug, where the energy sits) and for
checking afterwards.

## Results

`Net(500)` on the cases gives logits [Normal, IR, B, OR]:

- Case 0 (OR): [4, 2.09, 2.40, **26.55**], classified **OR**.
- Cases 1–5 (Normal): every fault score is between 1.9 and 3.02, so all are classified **Normal**.

**Expected: 6/6 correct (balanced accuracy 1.0).**

Robustness checks (scripts in `an/`, not part of the network):

- The output is identical when the input is scaled by 1e-3 or 1e3.
- Synthetic IR (BPFI impacts, 1x amplitude modulation), B (2·BSF, FTF modulation) and OR impulse trains at half
  the healthy RMS, added to a healthy window, are detected as the right class at 200, 500, 1000 and 2000 rpm.
  The winning scores range from 29 to 92, while the wrong classes stay at 5.5 or below.
- The 5 healthy windows evaluated with assumed speeds from 200 to 2000 rpm (37 speeds, 185 runs) give 0 false
  alarms. The highest fault score was 3.75.

## Caveats and next steps

- A 4 s window assumes near-constant speed. Under strong acceleration (more than about 1 % change in 4 s), the
  lines smear across the slip window. Order tracking would fix this.
- A B fault raises the IR score a little (5.5 in the synthetic test, from FTF-modulated sidebands). Argmax still
  picks B, but a weak B fault could be mislabelled. Real IR and B examples are needed to confirm the IR and B paths.
- The healthy margin is about 1 unit below TAU (worst 3.02 at the true speed, 3.75 in the speed sweep). That is
  enough given the Rayleigh argument, but it is the parameter to watch if false alarms appear in service.
