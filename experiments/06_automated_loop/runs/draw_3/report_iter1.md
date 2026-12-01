# Failure report: network `iter1` on the 20 feedback cases (draw 3)

Balanced accuracy on the 20 cases: 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 5 | 0 |
| OR | 0 | 0 | 0 | 5 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.2 | 0.1 / 0.1 / 0.2 / 0.0 / 0.1 / 0.1 / 1.0 / 1.1 |
| 3000-6000 | 4.6 | -0.0 / -0.0 / -0.0 / -0.1 / 0.2 / 0.1 / 0.1 / 0.3 |
| 6000-10000 | 1.4 | -0.0 / 0.1 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: IR (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 7.3 | 0.3 / -0.3 / 5.5 / 2.5 / 0.1 / 1.0 / 3.5 / 4.2 |
| 3000-6000 | 6.8 | -0.0 / -0.2 / 6.0 / 2.2 / -0.1 / 0.5 / 3.4 / 2.1 |
| 6000-10000 | 1.4 | 0.2 / -0.0 / 1.3 / 0.2 / 0.1 / -0.0 / 0.2 / 0.1 |
| 10000-16000 | 0.2 | -0.0 / -0.0 / 0.1 / 0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.1 | -0.0 / -0.0 / 0.1 / 0.0 / -0.0 / 0.0 / 0.1 / 0.1 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 100%, BSF 60%, 2xBSF 0%, FTF 0%, 1x shaft 60%, 2x shaft 100%

## True class: B (5 windows; fault sizes in mils: [7, 14])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.2 | 1.4 / 0.4 / 0.2 / 0.7 / 0.5 / 2.3 / 1.7 / 1.9 |
| 3000-6000 | 3.6 | 0.8 / 0.9 / 0.4 / 0.6 / 0.6 / 2.6 / 0.9 / 0.6 |
| 6000-10000 | 0.5 | -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.0 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 40%, 1x shaft 20%, 2x shaft 20%

## True class: OR (5 windows; fault sizes in mils: [7, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 9.3 | 8.6 / 4.3 / -0.2 / 0.2 / -0.1 / 1.9 / 3.0 / 1.5 |
| 3000-6000 | 8.8 | 8.3 / 2.2 / -0.2 / -0.1 / -0.1 / 2.9 / 2.9 / 2.4 |
| 6000-10000 | 1.9 | 1.8 / 1.2 / 0.0 / -0.0 / -0.0 / 0.2 / 0.4 / 0.4 |
| 10000-16000 | 0.5 | 0.4 / 0.2 / -0.0 / -0.0 / -0.0 / 0.1 / 0.2 / 0.1 |
| 16000-22000 | 0.5 | 0.4 / 0.2 / -0.0 / 0.0 / 0.0 / 0.2 / 0.2 / 0.1 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 60%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 40%, 1x shaft 40%, 2x shaft 40%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1730 | 3.00 / 1.74 / 2.20 / 2.19 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 1.79 / 1.87 / 2.80 |
| 2 | Normal | Normal | 0 | 1730 | 3.00 / 2.08 / 1.55 / 2.09 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 2.20 / 1.88 / 2.20 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 1.62 / 1.75 / 1.41 |
| 5 | IR | IR | 14 | 1750 | 0.00 / 10.03 / 6.00 / 1.49 |
| 6 | IR | IR | 7 | 1730 | 0.00 / 26.63 / 6.00 / 3.38 |
| 7 | IR | IR | 7 | 1730 | 0.00 / 20.93 / 6.00 / 0.83 |
| 8 | IR | IR | 14 | 1730 | 0.00 / 8.02 / 6.00 / 2.33 |
| 9 | IR | IR | 21 | 1730 | 0.00 / 9.75 / 6.00 / 1.68 |
| 10 | B | B | 14 | 1730 | 0.00 / 2.62 / 6.00 / 3.27 |
| 11 | B | B | 7 | 1750 | 0.00 / 1.78 / 6.00 / 3.49 |
| 12 | B | B | 7 | 1730 | 0.00 / 1.68 / 6.00 / 3.57 |
| 13 | B | B | 14 | 1730 | 0.00 / 1.52 / 6.00 / 2.13 |
| 14 | B | B | 7 | 1730 | 0.00 / 2.03 / 6.00 / 4.62 |
| 15 | OR | OR | 7 | 1750 | 0.00 / 1.60 / 6.00 / 35.30 |
| 16 | OR | OR | 7 | 1750 | 0.00 / 1.72 / 6.00 / 63.95 |
| 17 | OR | OR | 7 | 1750 | 0.00 / 1.43 / 6.00 / 25.14 |
| 18 | OR | OR | 21 | 1730 | 0.00 / 3.22 / 6.00 / 12.47 |
| 19 | OR | OR | 7 | 1750 | 0.00 / 2.49 / 6.00 / 37.29 |