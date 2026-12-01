# Failure report: network `iter1` on the 20 feedback cases (draw 5)

Balanced accuracy on the 20 cases: 0.85

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 3 | 2 |
| OR | 0 | 1 | 0 | 4 |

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
| 0 | Normal | Normal | 0 | 1750 | 5.75 / 0.18 / 0.23 / 0.35 |
| 1 | Normal | Normal | 0 | 1750 | 5.69 / 0.39 / 0.28 / 0.23 |
| 2 | Normal | Normal | 0 | 1750 | 5.82 / 0.20 / 0.26 / 0.23 |
| 3 | Normal | Normal | 0 | 1730 | 5.66 / 0.19 / 0.18 / 0.60 |
| 4 | Normal | Normal | 0 | 1730 | 5.56 / 0.24 / 0.16 / 0.30 |
| 5 | IR | IR | 21 | 1730 | -3.91 / 2.48 / 1.01 / 1.72 |
| 6 | IR | IR | 7 | 1730 | -2.22 / 5.15 / 0.02 / 1.51 |
| 7 | IR | IR | 14 | 1750 | -1.67 / 3.42 / 1.09 / 2.04 |
| 8 | IR | IR | 7 | 1730 | -2.26 / 5.11 / 0.01 / 1.58 |
| 9 | IR | IR | 14 | 1730 | -1.99 / 3.33 / 0.98 / 2.24 |
| 10 | B | OR | 21 | 1730 | -3.10 / 2.20 / 1.36 / 3.16 |
| 11 | B | B | 14 | 1730 | -0.64 / 0.99 / 2.73 / 1.24 |
| 12 | B | B | 14 | 1750 | 0.82 / 0.92 / 2.49 / 1.20 |
| 13 | B | B | 21 | 1750 | -4.30 / 1.67 / 3.39 / 1.58 |
| 14 | B | OR | 7 | 1750 | 0.57 / 0.91 / 0.52 / 1.35 |
| 15 | OR | OR | 21 | 1750 | -5.64 / 1.75 / 1.48 / 4.79 |
| 16 | OR | IR | 14 | 1750 | 0.50 / 1.84 / 0.64 / 1.41 |
| 17 | OR | OR | 14 | 1750 | 0.66 / 0.67 / 1.30 / 1.75 |
| 18 | OR | OR | 21 | 1730 | -6.14 / 1.66 / 1.26 / 4.09 |
| 19 | OR | OR | 7 | 1750 | -8.01 / 0.75 / 0.50 / 8.99 |