# Rationale

No per-network information exists beyond the repair type, so networks with the same repair get identical forecasts.
Values = machine baseline + repair-type adjustment (`build_predictions.py`).

## Machine baselines (main signal)
- **T1 (CWRU, unseen recordings):** same rig, sensor and geometry as development, so lowest miss rates. OR is easiest,
  IR next. Ball faults on CWRU are notoriously weak and often look like race faults, so miss_B and ball_as_races stay high.
  The threshold is not recalibrated here (rule only for T2-T6), so false alarms are moderate.
- **T2 (HAUST, LDV):** same speed and similar bearing, but a different sensor (velocity differentiated to acceleration
  boosts high-frequency noise) and assumed geometry: moderate degradation.
- **T3 (Aalen 6314):** large bearing, low speed, gearbox-like load and two torques (one healthy calibration may not
  cover all conditions), catalogue geometry assumed: weaker impacts, higher miss rates and false alarms.
- **T4 (WUST rollers):** cylindrical roller bearing, very low speeds (300 rpm), 20 kHz, several loads: weakest impulses
  and different defect-frequency behaviour, so the highest miss rates.
- **T5 (SUT-STEL):** housed bearing, many speed/torque combinations and two sensor positions: transmission path and
  operating-point spread hurt detection and threshold calibration.
- **T6 (MCC5 motor + gearbox):** right bearing type, but 12.8 kHz sampling can cut off a demodulation band chosen at
  48 kHz, and gear-mesh content raises false alarms and confusions.

## Repair-type adjustments
- A repair for a missed fault type lowers that miss rate (IR −0.15, OR −0.10, B −0.20 on T1) at the cost of a small
  rise in false alarms (more sensitivity).
- Ball repairs (loosening the ball criterion) also push race windows toward "ball" (races_as_ball up) and reduce
  ball_as_races.
- Repairs were tuned to CWRU, so their effect is applied at half strength on T2-T6.

Probabilities are clipped to [0.03, 0.95].
