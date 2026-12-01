# Failure report: network `iter2` on the 20 feedback cases (draw 1)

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
| 1000-3000 | 1.3 | 0.1 / 0.1 / 0.1 / 0.1 / 0.0 / 0.2 / 0.8 / 1.2 |
| 3000-6000 | 4.3 | 0.1 / -0.0 / -0.1 / -0.0 / -0.1 / 0.1 / 0.0 / 0.3 |
| 6000-10000 | 1.3 | -0.0 / 0.0 / -0.0 / 0.0 / -0.0 / 0.0 / 0.1 / 0.4 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: IR (5 windows; fault sizes in mils: [7, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 7.9 | 0.2 / -0.1 / 5.6 / 2.5 / 0.0 / 0.5 / 3.5 / 5.7 |
| 3000-6000 | 7.1 | 0.3 / -0.3 / 6.4 / 2.2 / -0.3 / 0.6 / 4.0 / 2.5 |
| 6000-10000 | 1.4 | -0.0 / -0.0 / 1.3 / 0.1 / -0.0 / -0.0 / 0.1 / 0.0 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / 0.1 / 0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.2 | 0.0 / -0.0 / 0.2 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 100%, BSF 60%, 2xBSF 0%, FTF 0%, 1x shaft 60%, 2x shaft 100%

## True class: B (5 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.9 | 1.6 / 0.8 / 0.3 / 0.7 / 0.2 / 2.4 / 1.9 / 2.5 |
| 3000-6000 | 3.7 | 1.6 / 0.6 / 1.1 / 0.6 / 0.3 / 2.4 / 1.1 / 0.7 |
| 6000-10000 | 0.4 | -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 / 0.1 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 20%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 40%, 1x shaft 0%, 2x shaft 60%

## True class: OR (5 windows; fault sizes in mils: [7, 14])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 8.2 | 7.9 / 4.0 / 0.1 / 0.3 / 0.1 / 1.4 / 2.1 / 2.3 |
| 3000-6000 | 8.6 | 8.3 / 2.5 / -0.0 / 0.2 / -0.1 / 2.0 / 1.6 / 1.3 |
| 6000-10000 | 1.9 | 1.8 / 1.4 / -0.0 / -0.0 / 0.0 / 0.0 / 0.3 / 0.3 |
| 10000-16000 | 0.3 | 0.3 / 0.2 / -0.0 / -0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.3 | 0.3 / 0.2 / 0.0 / 0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 80%, 2xBPFO 80%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 40%, 1x shaft 20%, 2x shaft 20%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1730 | 5.52 / 0.41 / 3.00 / 1.35 |
| 1 | Normal | Normal | 0 | 1730 | 5.50 / 1.11 / 3.00 / 1.17 |
| 2 | Normal | Normal | 0 | 1750 | 5.53 / 0.62 / 3.00 / 0.49 |
| 3 | Normal | Normal | 0 | 1750 | 5.43 / 0.20 / 3.00 / 0.39 |
| 4 | Normal | Normal | 0 | 1730 | 5.42 / -0.07 / 3.00 / 1.05 |
| 5 | IR | IR | 21 | 1730 | -5.49 / 8.37 / 3.00 / 0.68 |
| 6 | IR | IR | 7 | 1730 | 0.64 / 8.91 / 3.00 / -0.11 |
| 7 | IR | IR | 21 | 1730 | -5.22 / 9.10 / 3.42 / 1.34 |
| 8 | IR | IR | 21 | 1750 | -4.80 / 9.30 / 3.00 / 0.85 |
| 9 | IR | IR | 7 | 1750 | 0.25 / 9.42 / 3.00 / -0.01 |
| 10 | B | B | 14 | 1730 | 1.59 / 0.69 / 6.78 / 1.92 |
| 11 | B | B | 7 | 1750 | -0.34 / 0.69 / 3.00 / 1.04 |
| 12 | B | B | 14 | 1730 | 1.95 / 0.63 / 5.00 / 2.31 |
| 13 | B | B | 21 | 1750 | -2.95 / 1.97 / 3.00 / 1.73 |
| 14 | B | B | 7 | 1750 | -0.37 / 0.98 / 3.00 / 2.13 |
| 15 | OR | OR | 14 | 1730 | -0.70 / 1.88 / 3.00 / 3.44 |
| 16 | OR | OR | 7 | 1750 | -7.22 / -0.11 / 3.00 / 11.24 |
| 17 | OR | OR | 7 | 1730 | -2.38 / 0.49 / 3.00 / 9.15 |
| 18 | OR | OR | 7 | 1750 | -3.85 / 0.22 / 3.00 / 9.02 |
| 19 | OR | OR | 7 | 1730 | -6.98 / 0.10 / 3.00 / 10.67 |