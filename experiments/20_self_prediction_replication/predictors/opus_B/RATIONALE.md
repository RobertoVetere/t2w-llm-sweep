# Rationale for predictions.json

`make_predictions.py` builds the file. For each network it sets a prior on T1, then adds a machine delta and some per-network adjustments in logit space, and clips the result to [0.03, 0.97]. The file covers 1190 cells. "Detects" is read as "any fault alarm", whatever class is predicted.

## 1. Which v1 the network came from
Each network is v1 with one detector put back. The two detectors it did not change keep v1's diluted weighted-mean templates.
- **Group A (OR added: 01 03 07 10 13 15 16 17 20 23 28 29 32 33 35).** IR stays v1's mean of (BPFI, 3xBPFI, BPFI±1x). On the CWRU IR windows seen in other notes, that mean gives about 2 for 14/21 mil faults, which is below TAU. So miss_IR is high even on T1 (0.6).
- **Group B (IR added: 02 04 06 08 09 11 12 14 21 22 24 25 27 30 31).** OR stays v1's mean of (BPFO, 2xBPFO). It scores about 1.9 on the 14-mil window and about 3.0 on the 21-mil window, so miss_OR is about 0.5 on T1.
- **Group C (ball branch added: 05 18 19 26 34).** The IR and OR detectors are v1's. The new ball evidence (FTF lines, spectral concentration, kurtosis) also fires on impulsive race faults. That lowers the miss rates, but races_as_ball is high (0.65-0.75; 0.35 for 34, which is FTF-only).

## 2. How sensitive the restored detector is
The same rule is applied to the logged z-values (OR 7/14/21 mil: BPFO 10-12 / 3.3 / 4.9, 2xBPFO weak for small faults; IR: BPFI 3.6-9.7, 2xBPFI often weak):
- **Most sensitive:** max rule or fundamental only (03, 07, 16, 20, 23 for OR; 09, 12 for IR) and the scale-free or matched-filter forms (04, 11). These get the lowest miss rates.
- **Middle:** 1/0.5 means.
- **Least sensitive:** 1/1 means (10, 33, 21, 31) and three-harmonic means (29, 35). They dilute small faults.
- **Ball windows:** these give OR scores of about 2-3 on CWRU. Sensitive race detectors therefore detect them, but call them races. That gives a lower miss_B and a higher ball_as_races (03, 16, 23).

## 3. Machines
- **T1:** TAU = 3 is not calibrated here, and v1 had no false alarms, so false_alarms is low.
- **T2 (6206, 1804 rpm, 48 kHz):** nearly the 6205 kinematics and a clean rig. This is the easiest transfer.
- **T3 (6314, catalogue geometry):** BPFO is about 3.08x, BPFI about 4.92x and BSF about 2.05x. Each of these sits within the slot tolerance of a shaft harmonic, which also covers 2xBSF and 4xBSF.
  - The defects are small (laser-made) and the bearing is large.
  - Expected result: high misses, because healthy shaft tones raise the calibrated threshold, and many IR/OR windows called ball.
  - 15 and 28, which mask shaft harmonics on the OR detector, lose their OR detector almost completely.
- **T4 (N205 rollers, 300-1200 rpm, 20 kHz):** low fault frequencies and dense shaft-harmonic leakage. At low speed BPFO is about 5.2x, close to 5x, and 2xBSF is close to BPFO. Expect more misses and more cross-class confusion.
- **T5 (UC206, 600-1200 rpm, laser faults, five torques, two positions) and T6 (motor plus gearbox, 12.8 kHz, varying torque):** moderate degradation.
- **False alarms on T3-T6:** the threshold is calibrated on one healthy recording, and these machines run under several conditions, so false alarms rise (about 0.2).

## 4. Risks specific to individual networks
- **Shaft-order evidence in the IR score (06 most, then 22, 27, 08):** more misses and false alarms on machines with geared or multiple conditions. In 06 the BSF term also pulls ball windows into IR.
- **18 (cross-band power concentration):** the feature breaks when the sampling rate leaves the 6-10 kHz band empty or attenuated (T6, T4). Expect false alarms, misses, and everything called ball.
- **26 (kurtosis up to 16 kHz, branch capped at TAU+1):** risk from empty high bands on the low-sampling-rate machines. On impulsive gearboxes the branch may be dead after calibration.
- **19:** false alarms from impulsive gearboxes.
- **05 and 34 (FTF):** FTF falls near or below the 5 Hz grid edge at low rpm. Drift there raises false alarms on T4 and T5, and cage modulation from OR faults pushes races into ball.
- **23 (single line, effective z > 2):** slightly more false alarms on T1.
- **24 (two bands must agree):** fewer false alarms, but more IR misses at 12.8 kHz.
- **11 (explains away ball cage sidebands):** less ball-to-IR leakage.

These are reasoned priors, not fitted. Calibration fixes the threshold scale, so the forecasts mainly rank networks by template sensitivity and by how robust their slots are to the new geometries.
