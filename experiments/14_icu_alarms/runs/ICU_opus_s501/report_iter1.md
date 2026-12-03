# Failure report: network `iter1` on the 6 cases

Correct: 6/6 (balanced accuracy 1.00)

## Per case (each from a different patient unless noted)

- case 0: expert label FALSE alarm, network says FALSE alarm, logits [0.97, -0.97]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -0.92 to 0.57; ECG secondary: range -0.88 to 0.48; PLETH: range 0.40 to 0.67; ABP: range 40.94 to 178.06

- case 1: expert label TRUE VT, network says TRUE VT, logits [-1.59, 1.59]. Channels available: ECG primary, ECG secondary, PLETH. ECG primary: range -1.53 to 0.77; ECG secondary: range -1.85 to 0.84; PLETH: range 0.24 to 1.00

- case 2: expert label TRUE VT, network says TRUE VT, logits [-2.39, 2.39]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -0.68 to 0.67; ECG secondary: range -0.50 to 0.71; PLETH: range 3.27 to 4.88; ABP: range 38.60 to 135.40

- case 3: expert label FALSE alarm, network says FALSE alarm, logits [3.86, -3.86]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -0.41 to 0.66; ECG secondary: range -0.48 to 0.33; PLETH: range 3.80 to 5.40; ABP: range 123.20 to 192.00

- case 4: expert label FALSE alarm, network says FALSE alarm, logits [2.77, -2.77]. Channels available: ECG primary, ECG secondary, PLETH. ECG primary: range -0.45 to 0.81; ECG secondary: range -0.71 to 0.42; PLETH: range 0.96 to 6.59

- case 5: expert label FALSE alarm, network says FALSE alarm, logits [1.14, -1.14]. Channels available: ECG primary, ECG secondary, PLETH. ECG primary: range -1.37 to 0.85; ECG secondary: range -0.34 to 3.78; PLETH: range 0.10 to 0.97
