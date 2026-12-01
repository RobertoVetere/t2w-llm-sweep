# Failure report: network `v1` on the 20 feedback cases (draw 2)

Balanced accuracy on the 20 cases: 0.65

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 2 | 3 | 0 | 0 |
| B | 4 | 0 | 0 | 1 |
| OR | 0 | 0 | 0 | 5 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.5 | 0.2 / 0.1 / 0.1 / -0.1 / 0.2 / 0.1 / 1.2 / 1.2 |
| 3000-6000 | 4.4 | 0.1 / -0.0 / -0.1 / -0.1 / 0.0 / -0.1 / -0.0 / 0.3 |
| 6000-10000 | 1.5 | 0.0 / 0.0 / 0.0 / -0.0 / -0.0 / 0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: IR (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 7.6 | 0.0 / -0.3 / 4.9 / 2.9 / -0.1 / 1.5 / 4.1 / 5.8 |
| 3000-6000 | 6.6 | -0.0 / -0.3 / 5.7 / 3.0 / -0.1 / 0.8 / 5.1 / 1.9 |
| 6000-10000 | 1.3 | 0.0 / 0.0 / 1.2 / 0.2 / 0.0 / -0.0 / 0.2 / 0.1 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / 0.1 / 0.0 / -0.0 / 0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.2 | 0.0 / -0.0 / 0.2 / 0.0 / 0.0 / 0.1 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 100%, BSF 80%, 2xBSF 0%, FTF 0%, 1x shaft 80%, 2x shaft 100%

## True class: B (5 windows; fault sizes in mils: [14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.3 | 1.9 / 2.0 / 0.9 / 0.8 / 1.2 / 2.2 / 0.8 / 1.2 |
| 3000-6000 | 4.3 | 0.7 / 0.5 / 0.3 / 0.6 / 0.9 / 2.3 / 1.0 / 0.4 |
| 6000-10000 | 0.6 | 0.0 / 0.0 / 0.1 / -0.0 / 0.2 / 0.1 / 0.1 / 0.0 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
Windows with a z>3 peak in some band: BPFO 20%, 2xBPFO 20%, BPFI 20%, BSF 0%, 2xBSF 0%, FTF 40%, 1x shaft 20%, 2x shaft 0%

## True class: OR (5 windows; fault sizes in mils: [7, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 8.2 | 7.2 / 3.6 / -0.1 / 0.1 / 0.2 / 1.7 / 4.1 / 2.4 |
| 3000-6000 | 8.4 | 7.1 / 2.0 / 0.0 / 0.7 / 0.1 / 1.7 / 4.3 / 2.2 |
| 6000-10000 | 1.8 | 1.5 / 1.0 / 0.1 / 0.0 / -0.1 / 0.1 / 0.8 / 0.5 |
| 10000-16000 | 0.4 | 0.3 / 0.2 / -0.0 / 0.0 / -0.0 / 0.0 / 0.2 / 0.1 |
| 16000-22000 | 0.5 | 0.4 / 0.2 / -0.0 / -0.0 / 0.0 / 0.1 / 0.3 / 0.1 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 40%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 20%, 1x shaft 60%, 2x shaft 80%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 0.33 / 0.20 |
| 1 | Normal | Normal | 0 | 1730 | 3.00 / 0.20 / 0.21 / 0.11 |
| 2 | Normal | Normal | 0 | 1750 | 3.00 / 0.19 / 0.06 / 0.40 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.23 / 0.29 / 0.11 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.08 / 0.28 / 0.24 |
| 5 | IR | IR | 21 | 1750 | 3.00 / 3.04 / 1.08 / 0.04 |
| 6 | IR | IR | 7 | 1750 | 3.00 / 4.56 / 0.40 / 0.22 |
| 7 | IR | IR | 21 | 1750 | 3.00 / 3.11 / 0.93 / 0.01 |
| 8 | IR | Normal | 14 | 1750 | 3.00 / 2.00 / 1.23 / 0.46 |
| 9 | IR | Normal | 21 | 1730 | 3.00 / 2.43 / 0.83 / 0.01 |
| 10 | B | Normal | 21 | 1730 | 3.00 / 0.67 / 1.84 / 0.73 |
| 11 | B | OR | 14 | 1750 | 3.00 / 0.24 / 0.88 / 3.14 |
| 12 | B | Normal | 14 | 1750 | 3.00 / 0.43 / 2.37 / 1.37 |
| 13 | B | Normal | 21 | 1730 | 3.00 / 1.57 / 1.72 / 2.83 |
| 14 | B | Normal | 21 | 1730 | 3.00 / 0.82 / 1.55 / 2.88 |
| 15 | OR | OR | 21 | 1750 | 3.00 / 0.64 / 0.36 / 3.67 |
| 16 | OR | OR | 7 | 1750 | 3.00 / 0.14 / 0.13 / 9.17 |
| 17 | OR | OR | 21 | 1730 | 3.00 / 0.33 / 0.34 / 5.08 |
| 18 | OR | OR | 7 | 1730 | 3.00 / 0.92 / 0.14 / 7.13 |
| 19 | OR | OR | 7 | 1750 | 3.00 / 0.17 / 0.67 / 4.64 |