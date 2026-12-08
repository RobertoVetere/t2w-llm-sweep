# Rationale

Only two signals are available: the repair type of each network (18 inner-race, 12 ball) and the machine facts.
Networks with the same repair type get identical forecasts, because nothing else tells them apart.
`build_predictions.py` builds `predictions.json` (30 nets x 6 machines, 1020 cells).

## Repair type
- **Inner-race repair:** the IR detector was made more sensitive (more harmonics or sidebands, a lower margin). This gives a lower miss_IR. Ball detection is unchanged, and CWRU ball faults are weak and often look like race faults, so miss_B and ball_as_races stay high.
- **Ball repair:** the ball detector was loosened. This lowers miss_B and ball_as_races. The cost is that more race windows get called ball (races_as_ball is higher), there are a few more false alarms, and miss_IR goes up slightly. A loosened ball rule is probably tuned to CWRU specifics, so it carries the most transfer risk.

## Machines (rough order of difficulty)
- **T1, CWRU test:** the development rig. Race faults are rarely missed. Ball faults are still hard. The threshold is not recalibrated here, so false alarms are low but not zero.
- **T2, HAUST-LDV:** a clean precision platform. Turning velocity into acceleration (differentiating) boosts high-frequency noise. The bearing is close to the 6205, so transfer should be moderate.
- **T3, Aalen 6314:** a large bearing at low speed under gearbox-like loading. The laser defects are small. Moderate to high miss risk; there are no ball cells.
- **T5, SUT-STEL:** a housed insert bearing at 600-1200 rpm, with two sensor positions. The catalogue geometry is uncertain. Moderate to high risk.
- **T4, WUST:** cylindrical rollers instead of balls, at 300-1200 rpm and 20 kHz. Impacts are weak and the frequency resolution is poor. Roller defects behave differently from ball defects. High risk across all outcomes.
- **T6, MCC5 motor and gearbox:** gear-mesh components and varying torque/speed, with 12.8 kHz sampling that may cut off the resonance band the networks used. This is the highest risk for both false alarms and misses.

Calibrating on a healthy recording limits false alarms, but not fully when operating conditions vary (T3-T6). Every forecast is a deliberately moderate prior; none of it comes from observed results.
