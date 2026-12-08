# Rationale for predictions.json

`build_predictions.py` builds the file. For each machine it starts from a baseline probability for each outcome, then adds logit adjustments for each network, plus a few extras that apply only to one machine-network pair. Every number is a judgement call taken from the notes. Nothing was fitted or run.

## 1. Which class each network actually built (the main signal)
Every network is the same v1 envelope-spectrum net (z-scored lines, TAU = 3) with one class rebuilt. The other two classes keep v1's detectors.
- **IR added** (03, 04, 06, 07, 10, 14, 17, 18, 22, 24, 26, 27, 28, 30, 31): these keep v1's OR template, an equal-weight mean of BPFO and 2xBPFO. That mean dilutes weak OR faults. On CWRU's 14-mil case it gives ~1.9 and on the 21-mil case ~2.6-3.0, so miss_OR is higher.
- **OR added** (01, 05, 08, 09, 11, 13, 15, 20, 21, 23, 25, 32, 33, 34, 35): these keep v1's IR template, a mean of BPFI, 3xBPFI and the BPFI±1x sidebands. The 3xBPFI line and the sidebands are usually weak, so moderate IR faults fall below 3 (14 and 21 mil come out at ~2.2-2.4). miss_IR is much higher.
- **B added** (02, 12, 16, 19, 29): these keep v1's IR and OR detectors. Every other network keeps v1's ball template (2BSF, 4BSF, 0.5·BSF). Several notes show that template scoring ~0.4-1.7 on real ball windows, so miss_B is high everywhere (~0.8-0.85).

## 2. How sensitive each detector is
- Detectors that fire on one strong line get a lower miss probability and more false alarms and ball→race confusion. This covers fundamental-only or max-rule detectors (01, 09 iter2, 04, 13, 27, 33) and 25, which fires at z > 2.
- Equal-weight multi-harmonic means get a higher miss probability (05, 11, 14, 18, 23, 35).
- Conservative rules get a higher miss probability and fewer false alarms. These are net_31 (a line must appear in two passbands), net_15 (shaft-synchronous mask) and net_32 (rejection rule).
- Templates that use 1x/2x shaft lines or BSF in the IR template (10, and less so 22, 28, 30) get more false alarms on gear-driven machines. In net_10's case, ball windows can also be called IR.
- net_33 has a max rule that includes BPFO+1x. That slot overlaps 2xBSF, so ball windows are likely to be called OR.

## 3. Ball branches and the confusions they cause
- **Kurtosis (12, 29) and resonance concentration (19):** any impulsive race window whose lines stay under TAU becomes "ball". So races_as_ball is high (~0.6-0.85), and false alarms rise on spiky (LDV) or gear-driven machines.
- **net_19** also compares band power up to 10 kHz. That ratio breaks when the sampling rate leaves a band empty: T6 (12.8 kHz) and partly T4 (20 kHz). The result is large miss and false-alarm probabilities there.
- **FTF/cage routes (02, 16):** OR windows often carry FTF lines (net_08, net_13), which raises races_as_ball. FTF is ~2 Hz at 300 rpm on T4, below the 5-600 Hz grid. Neither network has a guard for this, so it is a crash/degradation risk there.

## 4. Machine facts
- **T1 (CWRU):** this is the development rig and the threshold is not recalibrated. False alarms are low (every note shows healthy windows ≤ 0.6 against 3). Ball faults are poorly line-visible. The 14-mil IR and OR cases are known to be weak.
- **T2 (6206, LDV):** the geometry is almost the same as the 6205, so the collision rules behave the same. The sensor is the risk: a differentiated velocity signal is noisy and spiky.
- **T3 (6314, gear-like load, 1000/2000 rpm):** BPFO ≈ 3.08x, BPFI ≈ 4.92x and BSF ≈ 2.05x all sit next to shaft harmonics. That raises misses after calibration, false alarms and races_as_ball. net_15's mask and net_32's rule remove or weaken the BPFO slot here, so their miss_OR is very high.
- **T4 (N205, 300-1200 rpm, 20 kHz):** low speed means weak impacts. With roller geometry, 2xBSF ≈ BPFO, which adds OR/roller confusion.
- **T5 (UCPH206, 600-1200 rpm, laser defects, two positions):** the defects are small and slow, so lines are weak.
- **T6 (6205 in a motor driving a gearbox, varying torque, 12.8 kHz):** the speed can smear within a window, and gear modulation is present. Bands above 6.4 kHz are empty.
- **Calibration on T2-T6:** calibrating on a healthy recording mostly limits false alarms. It can also push the threshold up, which raises the misses. Machines whose healthy recordings span several speeds or torques get a higher false-alarm baseline.

## Main uncertainties
I assumed that "detects" means the window gets the correct fault class, and I softened this for the kurtosis networks. I assumed signals are resampled to the 48 kHz input. I took the catalogue geometries as approximately right. The exact calibration rule ("experiment 09") is not described.
