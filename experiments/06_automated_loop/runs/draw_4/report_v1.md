# Failure report: network `v1` on the 20 feedback cases (draw 4)

Balanced accuracy on the 20 cases: 0.60

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 3 | 2 | 0 | 0 |
| B | 5 | 0 | 0 | 0 |
| OR | 0 | 0 | 0 | 5 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.1 | 0.1 / 0.1 / 0.1 / -0.0 / 0.1 / 0.1 / 0.7 / 0.8 |
| 3000-6000 | 4.4 | 0.1 / 0.0 / -0.1 / 0.0 / -0.0 / 0.1 / 0.1 / 0.3 |
| 6000-10000 | 1.2 | 0.0 / 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / -0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: IR (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 7.1 | 0.2 / -0.2 / 4.6 / 3.0 / 0.3 / 1.0 / 4.5 / 5.2 |
| 3000-6000 | 5.7 | 0.3 / -0.2 / 4.9 / 3.0 / -0.0 / 0.6 / 4.0 / 1.5 |
| 6000-10000 | 1.1 | 0.0 / -0.0 / 1.0 / 0.1 / -0.0 / -0.0 / 0.1 / 0.0 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / 0.1 / 0.0 / -0.0 / 0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.1 | 0.0 / -0.0 / 0.1 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 100%, BSF 80%, 2xBSF 0%, FTF 0%, 1x shaft 80%, 2x shaft 100%

## True class: B (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.5 | 1.9 / 0.6 / 0.5 / 1.2 / 1.1 / 2.8 / 0.9 / 2.2 |
| 3000-6000 | 3.6 | 1.2 / 0.2 / 0.3 / 1.4 / 0.5 / 2.6 / 1.6 / 0.8 |
| 6000-10000 | 0.5 | 0.1 / 0.0 / 0.1 / 0.1 / 0.0 / 0.0 / 0.1 / 0.1 |
| 10000-16000 | 0.1 | -0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 20%, 2xBPFO 0%, BPFI 0%, BSF 20%, 2xBSF 20%, FTF 40%, 1x shaft 20%, 2x shaft 20%

## True class: OR (5 windows; fault sizes in mils: [7, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 9.1 | 8.8 / 4.5 / -0.2 / -0.1 / -0.0 / 1.4 / 3.2 / 2.0 |
| 3000-6000 | 9.4 | 9.0 / 2.7 / -0.2 / 0.3 / -0.1 / 2.1 / 3.9 / 1.7 |
| 6000-10000 | 2.7 | 2.4 / 1.6 / -0.1 / -0.0 / 0.0 / 0.4 / 1.1 / 0.7 |
| 10000-16000 | 0.4 | 0.4 / 0.2 / -0.0 / 0.0 / 0.0 / 0.1 / 0.2 / 0.1 |
| 16000-22000 | 0.3 | 0.3 / 0.2 / -0.0 / 0.0 / 0.0 / 0.0 / 0.2 / 0.0 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 80%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 20%, 1x shaft 40%, 2x shaft 40%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.24 / 0.25 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 0.14 / 0.10 / 0.27 |
| 2 | Normal | Normal | 0 | 1750 | 3.00 / 0.08 / 0.02 / 0.08 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.05 / 0.20 / 0.34 |
| 4 | Normal | Normal | 0 | 1750 | 3.00 / 0.07 / 0.10 / 0.09 |
| 5 | IR | Normal | 14 | 1750 | 3.00 / 2.18 / 1.46 / 0.28 |
| 6 | IR | Normal | 21 | 1730 | 3.00 / 1.84 / 0.98 / 0.40 |
| 7 | IR | IR | 21 | 1750 | 3.00 / 3.24 / 1.18 / 0.08 |
| 8 | IR | Normal | 14 | 1750 | 3.00 / 2.13 / 1.11 / 0.32 |
| 9 | IR | IR | 7 | 1730 | 3.00 / 4.60 / 0.49 / 0.07 |
| 10 | B | Normal | 14 | 1730 | 3.00 / 0.93 / 1.66 / 1.11 |
| 11 | B | Normal | 21 | 1730 | 3.00 / 0.51 / 1.79 / 1.34 |
| 12 | B | Normal | 14 | 1750 | 3.00 / 0.64 / 2.50 / 0.94 |
| 13 | B | Normal | 7 | 1750 | 3.00 / 0.40 / 0.32 / 2.21 |
| 14 | B | Normal | 21 | 1730 | 3.00 / 1.21 / 0.71 / 2.34 |
| 15 | OR | OR | 7 | 1750 | 3.00 / 0.96 / 0.21 / 7.49 |
| 16 | OR | OR | 7 | 1750 | 3.00 / 0.17 / 0.16 / 9.09 |
| 17 | OR | OR | 7 | 1750 | 3.00 / 0.07 / 0.06 / 9.20 |
| 18 | OR | OR | 21 | 1730 | 3.00 / 0.43 / 0.17 / 5.07 |
| 19 | OR | OR | 21 | 1750 | 3.00 / -0.01 / 0.42 / 4.69 |