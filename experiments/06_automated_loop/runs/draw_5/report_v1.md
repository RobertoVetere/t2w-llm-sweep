# Failure report: network `v1` on the 20 feedback cases (draw 5)

Balanced accuracy on the 20 cases: 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 3 | 2 | 0 | 0 |
| B | 5 | 0 | 0 | 0 |
| OR | 2 | 0 | 0 | 3 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.2 | 0.1 / 0.1 / 0.1 / 0.0 / 0.1 / 0.1 / 1.0 / 0.9 |
| 3000-6000 | 4.1 | 0.0 / 0.0 / -0.0 / -0.0 / 0.1 / 0.3 / 0.1 / 0.7 |
| 6000-10000 | 1.4 | 0.0 / 0.0 / -0.0 / 0.0 / 0.0 / -0.0 / 0.1 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: IR (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 7.4 | 0.2 / -0.1 / 5.6 / 2.5 / 0.1 / 0.8 / 4.2 / 4.1 |
| 3000-6000 | 6.3 | 0.2 / -0.1 / 5.8 / 2.3 / -0.1 / 0.9 / 3.2 / 2.3 |
| 6000-10000 | 1.2 | -0.1 / -0.1 / 1.1 / 0.2 / 0.0 / -0.0 / 0.1 / 0.1 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / 0.1 / 0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.1 | 0.0 / -0.0 / 0.1 / 0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 100%, BSF 60%, 2xBSF 0%, FTF 0%, 1x shaft 60%, 2x shaft 100%

## True class: B (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.4 | 1.0 / 0.8 / 0.6 / 1.9 / 0.4 / 2.0 / 1.7 / 1.5 |
| 3000-6000 | 4.1 | 0.6 / 0.3 / 0.4 / 1.5 / 0.5 / 2.9 / 1.5 / 1.2 |
| 6000-10000 | 0.6 | 0.1 / -0.0 / -0.0 / -0.0 / 0.1 / 0.1 / 0.1 / 0.1 |
| 10000-16000 | 0.1 | -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 20%, 2xBSF 0%, FTF 60%, 1x shaft 0%, 2x shaft 20%

## True class: OR (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 6.8 | 4.8 / 2.1 / -0.0 / 0.5 / -0.0 / 1.4 / 3.6 / 3.3 |
| 3000-6000 | 6.5 | 5.2 / 1.2 / -0.0 / 0.3 / -0.0 / 1.2 / 3.5 / 1.7 |
| 6000-10000 | 1.7 | 1.3 / 0.8 / -0.0 / -0.1 / 0.1 / 0.3 / 0.9 / 0.5 |
| 10000-16000 | 0.3 | 0.2 / 0.1 / 0.0 / 0.0 / -0.0 / 0.1 / 0.2 / 0.1 |
| 16000-22000 | 0.3 | 0.3 / 0.1 / -0.0 / 0.0 / -0.0 / 0.1 / 0.2 / 0.0 |
Windows with a z>3 peak in some band: BPFO 60%, 2xBPFO 20%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 40%, 2x shaft 80%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1750 | 3.00 / 0.01 / 0.22 / 0.26 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.19 / 0.12 |
| 2 | Normal | Normal | 0 | 1750 | 3.00 / 0.10 / 0.17 / 0.09 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 0.33 / 0.60 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.23 / 0.32 / 0.10 |
| 5 | IR | Normal | 21 | 1730 | 3.00 / 1.86 / 1.21 / 0.45 |
| 6 | IR | IR | 7 | 1730 | 3.00 / 4.59 / 0.35 / 0.12 |
| 7 | IR | Normal | 14 | 1750 | 3.00 / 2.13 / 1.27 / 0.74 |
| 8 | IR | IR | 7 | 1730 | 3.00 / 4.65 / 0.44 / 0.01 |
| 9 | IR | Normal | 14 | 1730 | 3.00 / 2.14 / 1.45 / 0.28 |
| 10 | B | Normal | 21 | 1730 | 3.00 / 1.36 / 1.32 / 2.40 |
| 11 | B | Normal | 14 | 1730 | 3.00 / 0.50 / 0.58 / 1.24 |
| 12 | B | Normal | 14 | 1750 | 3.00 / 0.33 / 1.76 / 1.20 |
| 13 | B | Normal | 21 | 1750 | 3.00 / 0.57 / 1.69 / 0.97 |
| 14 | B | Normal | 7 | 1750 | 3.00 / 0.27 / 0.94 / 0.95 |
| 15 | OR | OR | 21 | 1750 | 3.00 / 0.07 / 0.34 / 4.79 |
| 16 | OR | Normal | 14 | 1750 | 3.00 / 0.46 / 0.59 / 1.16 |
| 17 | OR | Normal | 14 | 1750 | 3.00 / 0.48 / 0.95 / 1.57 |
| 18 | OR | OR | 21 | 1730 | 3.00 / 0.53 / 0.61 / 4.09 |
| 19 | OR | OR | 7 | 1750 | 3.00 / 0.01 / 0.12 / 8.99 |