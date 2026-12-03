# Failure report: network `v1` on the 6 cases

Correct: 5/6 (balanced accuracy 0.83)

## Per case (each from a different patient unless noted)

- case 0: expert label TRUE VT, network says FALSE alarm, logits [0.36, -0.36]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -4.14 to 6.38; ECG secondary: range -1.50 to 2.01; PLETH: range 0.23 to 0.79; ABP: range 61.63 to 118.44

- case 1: expert label TRUE VT, network says TRUE VT, logits [-1.33, 1.33]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -0.50 to 0.43; ECG secondary: range -0.67 to 0.87; PLETH: range 0.18 to 1.00; ABP: range 40.31 to 105.38

- case 2: expert label TRUE VT, network says TRUE VT, logits [-1.47, 1.47]. Channels available: ECG primary, ECG secondary, PLETH. ECG primary: range -0.84 to 0.76; ECG secondary: range -0.50 to 0.76; PLETH: range 0.29 to 0.72

- case 3: expert label FALSE alarm, network says FALSE alarm, logits [2.23, -2.23]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -1.95 to 0.81; ECG secondary: range -2.26 to 3.29; PLETH: range 0.34 to 0.63; ABP: range 46.31 to 117.56

- case 4: expert label FALSE alarm, network says FALSE alarm, logits [0.96, -0.96]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -3.93 to 5.57; ECG secondary: range -2.97 to 1.43; PLETH: range 3.04 to 4.98; ABP: range 30.60 to 144.80

- case 5: expert label FALSE alarm, network says FALSE alarm, logits [3.63, -3.63]. Channels available: ECG primary, ECG secondary, PLETH, ABP. ECG primary: range -0.16 to 1.87; ECG secondary: range -0.98 to 0.63; PLETH: range 1.63 to 6.09; ABP: range 68.60 to 188.00
