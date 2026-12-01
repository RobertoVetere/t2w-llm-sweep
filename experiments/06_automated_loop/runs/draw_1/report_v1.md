# Failure report: network `v1` on the 20 feedback cases (draw 1)

Balanced accuracy on the 20 cases: 0.55

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 3 | 2 | 0 | 0 |
| B | 4 | 0 | 0 | 1 |
| OR | 1 | 0 | 0 | 4 |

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
| 0 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 0.33 / 0.60 |
| 1 | Normal | Normal | 0 | 1730 | 3.00 / 0.26 / 0.32 / 0.41 |
| 2 | Normal | Normal | 0 | 1750 | 3.00 / 0.14 / 0.20 / 0.08 |
| 3 | Normal | Normal | 0 | 1750 | 3.00 / 0.07 / 0.10 / 0.09 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 0.12 / 0.17 |
| 5 | IR | Normal | 21 | 1730 | 3.00 / 2.29 / 1.06 / 0.27 |
| 6 | IR | IR | 7 | 1730 | 3.00 / 4.65 / 0.44 / 0.01 |
| 7 | IR | Normal | 21 | 1730 | 3.00 / 1.86 / 1.21 / 0.45 |
| 8 | IR | Normal | 21 | 1750 | 3.00 / 2.88 / 1.11 / 0.51 |
| 9 | IR | IR | 7 | 1750 | 3.00 / 4.43 / 0.27 / 0.01 |
| 10 | B | Normal | 14 | 1730 | 3.00 / 0.50 / 1.30 / 0.82 |
| 11 | B | Normal | 7 | 1750 | 3.00 / 0.55 / 0.40 / 1.95 |
| 12 | B | Normal | 14 | 1730 | 3.00 / 0.75 / 1.18 / 1.14 |
| 13 | B | OR | 21 | 1750 | 3.00 / 1.04 / 0.63 / 3.35 |
| 14 | B | Normal | 7 | 1750 | 3.00 / 0.77 / 0.43 / 2.21 |
| 15 | OR | Normal | 14 | 1730 | 3.00 / 0.94 / 0.37 / 1.62 |
| 16 | OR | OR | 7 | 1750 | 3.00 / -0.00 / 0.12 / 9.08 |
| 17 | OR | OR | 7 | 1730 | 3.00 / 0.39 / 0.44 / 5.46 |
| 18 | OR | OR | 7 | 1750 | 3.00 / 0.96 / 0.21 / 7.49 |
| 19 | OR | OR | 7 | 1730 | 3.00 / 0.08 / 0.16 / 8.75 |