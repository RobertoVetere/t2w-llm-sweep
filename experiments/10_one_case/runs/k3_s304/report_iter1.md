# Failure report: network `iter1` on the 8 cases

Balanced accuracy on these cases (classes present: Normal, B): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 0 | 0 | 3 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.2 | 0.3 / 0.2 / 0.2 / -0.0 / 0.1 / 0.3 / 0.8 / 1.2 |
| 3000-6000 | 4.4 | 0.1 / -0.1 / -0.0 / -0.1 / 0.1 / 0.0 / 0.1 / 0.2 |
| 6000-10000 | 1.4 | -0.0 / 0.0 / 0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (3 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.3 | 2.7 / 2.5 / 0.9 / -0.1 / 0.8 / 0.8 / 0.3 / 2.6 |
| 3000-6000 | 3.6 | 1.8 / 0.6 / 0.3 / 0.0 / 0.4 / 1.3 / 0.6 / 0.7 |
| 6000-10000 | 0.4 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
| 10000-16000 | 0.1 | 0.0 / 0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 67%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | B | 21 | 1750 | 3.00 / 1.04 / 4.00 / 3.35 |
| 1 | B | B | 14 | 1750 | 3.00 / 0.24 / 4.86 / 3.14 |
| 2 | B | B | 7 | 1750 | 3.00 / 0.59 / 3.48 / 2.21 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 2.87 / 0.24 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 2.87 / 0.54 |
| 5 | Normal | Normal | 0 | 1730 | 3.00 / 0.18 / 2.86 / 0.34 |
| 6 | Normal | Normal | 0 | 1730 | 3.00 / 0.16 / 2.89 / 0.42 |
| 7 | Normal | Normal | 0 | 1750 | 3.00 / 0.17 / 2.87 / 0.27 |