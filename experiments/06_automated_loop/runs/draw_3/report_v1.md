# Failure report: network `v1` on the 20 feedback cases (draw 3)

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
| 0 | Normal | Normal | 0 | 1730 | 3.00 / 0.21 / 0.23 / 0.13 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.19 / 0.12 |
| 2 | Normal | Normal | 0 | 1730 | 3.00 / 0.16 / 0.30 / 0.42 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.23 / 0.29 / 0.11 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.10 / 0.24 / 0.18 |
| 5 | IR | Normal | 14 | 1750 | 3.00 / 2.07 / 1.22 / 0.03 |
| 6 | IR | IR | 7 | 1730 | 3.00 / 4.82 / 0.60 / 0.37 |
| 7 | IR | IR | 7 | 1730 | 3.00 / 4.72 / 0.39 / 0.02 |
| 8 | IR | Normal | 14 | 1730 | 3.00 / 1.85 / 1.43 / 0.32 |
| 9 | IR | Normal | 21 | 1730 | 3.00 / 2.26 / 0.66 / 0.26 |
| 10 | B | Normal | 14 | 1730 | 3.00 / 0.50 / 1.30 / 0.82 |
| 11 | B | Normal | 7 | 1750 | 3.00 / 0.56 / 0.25 / 1.71 |
| 12 | B | Normal | 7 | 1730 | 3.00 / 0.70 / 0.62 / 1.95 |
| 13 | B | Normal | 14 | 1730 | 3.00 / 0.31 / 1.15 / 0.53 |
| 14 | B | Normal | 7 | 1730 | 3.00 / 1.14 / 0.79 / 2.08 |
| 15 | OR | OR | 7 | 1750 | 3.00 / 0.42 / 0.34 / 7.49 |
| 16 | OR | OR | 7 | 1750 | 3.00 / 0.07 / 0.06 / 9.20 |
| 17 | OR | OR | 7 | 1750 | 3.00 / 0.12 / 0.45 / 5.05 |
| 18 | OR | OR | 21 | 1730 | 3.00 / 0.74 / 0.16 / 4.34 |
| 19 | OR | OR | 7 | 1750 | 3.00 / 0.75 / 0.05 / 7.70 |