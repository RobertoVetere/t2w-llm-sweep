# Rationale for predictions.json

These forecasts come only from the authors' notes and the machine facts. No network was run. `tools/build_predictions.py` assembles the file. It sets a T1 prior for each net, adds a logit shift for each machine, then applies net-specific adjustments.

## 1. Two families of networks (read from the notes)
- **"Ball-miss" nets (01, 02, 06, 09, 11, 13, 14, 20, 29, 30).** v1 already had IR/OR detectors and these authors changed only the B channel, so their B detection is better than in the other family. The changes fall into these groups:
  - single-line rules or more slip tolerance: 01, 02, 14, 30
  - BSF plus cage line: 06
  - Stouffer combination across bands: 29
  - detectors that ignore line positions: resonance fraction (09) and kurtosis gates (11, 13). These nets also call race faults "B" when the race lines are weak, so their misses are lower but `races_as_ball` is higher.
  - corrected LayerNorm z-score with TAU 4.19 (20). It is the most sensitive net, but its healthy margin is the smallest, so it has the highest false-alarm prior.
- **"IR-miss" nets (03-05, 07, 08, 10, 12, 15-19, 21-28).** v1 had only a B template. These authors added IR/OR templates and kept v1's diluted B mean, so `miss_B` is high everywhere.
  - IR sensitivity is ranked by how strongly each template dilutes BPFI. The most sensitive are 23 (normalised by the fundamental), 27 (BPFI alone), 15 and 24. The least sensitive are the 1/0.5/0.25/0.25 means and the strict corroboration in 12.
  - **net_25 never added an OR template**, so `miss_OR` is about 0.9 or more on every machine.

## 2. Machine difficulty (shared logit shifts)
- **T1:** the same rig and sampling rate the nets were built on, with no threshold recalibration. CWRU IR and OR faults show clearly in the envelope spectrum; its ball faults are known to be hard. So race misses are low, ball misses high, false alarms low.
- **T2:** speed and bearing are close to CWRU (6206), and the platform is clean. The laser Doppler vibrometer signal is differentiated, which mainly hurts the resonance-fraction net (09), so its false-alarm probability goes up there.
- **T3:** 6314 with 8 balls. Every fault order sits about 0.08 orders from an integer shaft harmonic:
  - BPFO = 3.08x, BPFI = 4.92x, BPFI-1x = 3.92x.
  - BSF and 2xBSF also sit near 2x and 4x.
  - Consequences: healthy shaft lines leak into the fault slots, which raises false alarms and lowers sensitivity once the threshold is calibrated.
  - **net_08**'s shaft-harmonic exclusion filter drops every IR and OR line, so it is close to certain to miss both.
  - Single-line ball nets (02, 14, 29, 01, 06, 20) pick up 2x, 4x and 8x shaft lines, which raises their false-alarm and `races_as_ball` probabilities.
- **T4:** cylindrical rollers at 300-1200 rpm with catalogue geometry and 20 kHz sampling. This is the hardest machine:
  - Weak impacts at low speed, and the 1 Hz part of the tolerance covers about 0.2 orders.
  - 2xBSF lands on BPFO and on 5x shaft.
  - FTF falls below the 5 Hz bottom of the envelope grid, which hurts the cage-based nets 06 and 11.
  - Bands above Nyquist are dead or aliased. This matters most for net_20, whose LayerNorm epsilon is almost zero, so dead bands produce false alarms.
- **T5:** low speed, a housed bearing, two sensor positions and five torques. Misses are high, and the threshold calibrated on one healthy recording may not hold across the other operating conditions.
- **T6:** motor plus gearbox, 12.8 kHz sampling, varying torque. Gear energy and non-stationary operation raise the misses, and gear impacts and tones raise false alarms for the kurtosis nets (13, 11) and the resonance net (09).

## 3. Net-specific failure modes taken from the notes
- **net_19:** a construction-time overlap check raises an error when the slots of two classes overlap. By my calculation that happens on 6314 at 1000 rpm, on N205 at 600 rpm or below, and on UC206 at 600 rpm. Those conditions produce no detections, so misses go up on T3, T4 and T5.
- **net_13:** its kurtosis path sits at TAU ± 0.5 independent of the line scores, so recalibrating the threshold does not suppress impulsive healthy machines. False alarms stay elevated (most on T6).
- **Single-BSF ball rules** (02, 06, 20, 29, 30): on 6205-type geometry BPFI-3x falls inside the BSF slot, so on T1, T6 and at low speed these nets are more likely to call race faults "ball".
- **Detection that does not rely on lines** (09, 11, 13, partly 20): their misses are hurt less by the speed and geometry shifts (the machine shift is scaled by 0.6 for 09, 11 and 13, and 0.8 for 20).
- **`ball_as_races`:** CWRU-style ball faults often show race-like lines, and the IR-miss nets have no competitive B detector. Their prior is therefore about 0.4, versus about 0.3 for the ball-miss nets and for nets with strict race templates.
