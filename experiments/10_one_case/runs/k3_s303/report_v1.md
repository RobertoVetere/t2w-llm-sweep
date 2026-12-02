# Failure report: network `v1` on the 8 cases

Balanced accuracy on these cases (classes present: Normal, B): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 3 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.2 | 0.2 / 0.1 / 0.2 / -0.0 / 0.1 / 0.1 / 0.8 / 1.0 |
| 3000-6000 | 4.2 | 0.0 / -0.0 / 0.0 / 0.0 / 0.1 / 0.1 / 0.1 / 0.6 |
| 6000-10000 | 1.2 | -0.0 / 0.0 / 0.0 / 0.0 / -0.0 / -0.0 / 0.1 / 0.2 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (3 windows; fault sizes in mils: [7, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 3.9 | 2.1 / 1.2 / 0.7 / 0.9 / 0.4 / 2.4 / 1.1 / 2.8 |
| 3000-6000 | 3.0 | 0.4 / 0.9 / -0.1 / 1.7 / 0.2 / 1.6 / 1.2 / 0.8 |
| 6000-10000 | 0.6 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.3 |
| 10000-16000 | 0.0 | -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.1 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 33%, 2xBSF 0%, FTF 33%, 1x shaft 33%, 2x shaft 33%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | Normal | 7 | 1750 | 3.00 / 0.70 / 0.79 / 2.12 |
| 1 | B | Normal | 7 | 1730 | 3.00 / 0.83 / 0.50 / 2.50 |
| 2 | B | Normal | 21 | 1730 | 3.00 / 0.51 / 1.79 / 1.34 |
| 3 | Normal | Normal | 0 | 1750 | 3.00 / 0.07 / 0.10 / 0.09 |
| 4 | Normal | Normal | 0 | 1750 | 3.00 / 0.19 / 0.06 / 0.40 |
| 5 | Normal | Normal | 0 | 1730 | 3.00 / 0.05 / 0.31 / 0.09 |
| 6 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.19 / 0.12 |
| 7 | Normal | Normal | 0 | 1750 | 3.00 / 0.04 / 0.29 / 0.40 |