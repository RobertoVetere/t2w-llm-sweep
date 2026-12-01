# Failure report: network `iter1` on the 20 feedback cases (draw 4)

Balanced accuracy on the 20 cases: 0.90

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 5 | 0 | 0 |
| B | 0 | 0 | 3 | 2 |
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
| 0 | Normal | Normal | 0 | 1750 | 0.00 / -1.34 / -1.23 / -1.88 |
| 1 | Normal | Normal | 0 | 1750 | 0.00 / -1.44 / -1.25 / -1.85 |
| 2 | Normal | Normal | 0 | 1750 | 0.00 / -1.50 / -1.22 / -2.04 |
| 3 | Normal | Normal | 0 | 1730 | 0.00 / -1.53 / -1.28 / -1.79 |
| 4 | Normal | Normal | 0 | 1750 | 0.00 / -1.52 / -1.28 / -2.04 |
| 5 | IR | IR | 14 | 1750 | 0.00 / 0.60 / -0.16 / -1.84 |
| 6 | IR | IR | 21 | 1730 | 0.00 / 0.25 / -0.60 / -1.72 |
| 7 | IR | IR | 21 | 1750 | 0.00 / 1.66 / -0.18 / -2.05 |
| 8 | IR | IR | 14 | 1750 | 0.00 / 0.55 / -0.29 / -1.80 |
| 9 | IR | IR | 7 | 1730 | 0.00 / 3.02 / -1.34 / -2.05 |
| 10 | B | B | 14 | 1730 | 0.00 / -0.66 / 2.36 / -1.01 |
| 11 | B | B | 21 | 1730 | 0.00 / -1.07 / 1.40 / -0.78 |
| 12 | B | B | 14 | 1750 | 0.00 / -0.94 / 1.60 / -1.18 |
| 13 | B | OR | 7 | 1750 | 0.00 / -1.18 / -0.22 / 0.08 |
| 14 | B | OR | 21 | 1730 | 0.00 / -0.38 / -0.27 / 0.21 |
| 15 | OR | OR | 7 | 1750 | 0.00 / -0.62 / 0.49 / 5.37 |
| 16 | OR | OR | 7 | 1750 | 0.00 / -1.41 / -0.94 / 6.97 |
| 17 | OR | OR | 7 | 1750 | 0.00 / -1.52 / -1.03 / 7.07 |
| 18 | OR | OR | 21 | 1730 | 0.00 / -1.15 / -0.47 / 2.95 |
| 19 | OR | OR | 21 | 1750 | 0.00 / -1.59 / -0.33 / 2.57 |