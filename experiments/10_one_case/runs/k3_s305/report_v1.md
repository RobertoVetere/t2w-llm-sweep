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
| 1000-3000 | 1.3 | 0.2 / 0.2 / 0.2 / 0.0 / 0.1 / 0.0 / 1.1 / 0.7 |
| 3000-6000 | 4.7 | 0.1 / -0.0 / 0.0 / -0.1 / 0.0 / -0.0 / -0.1 / 0.4 |
| 6000-10000 | 1.3 | -0.0 / 0.0 / -0.0 / 0.0 / -0.0 / -0.0 / 0.1 / 0.3 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (3 windows; fault sizes in mils: [21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.7 | 1.6 / 0.5 / 1.1 / 1.8 / 1.8 / 1.8 / 1.8 / 1.2 |
| 3000-6000 | 4.5 | 0.6 / 0.2 / 0.5 / 1.3 / 1.4 / 1.2 / 1.7 / 0.6 |
| 6000-10000 | 0.9 | 0.1 / -0.0 / 0.1 / 0.1 / 0.4 / 0.3 / 0.2 / 0.0 |
| 10000-16000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.2 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 / 0.1 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 33%, FTF 33%, 1x shaft 67%, 2x shaft 0%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | Normal | 21 | 1750 | 3.00 / 0.91 / 1.75 / 1.73 |
| 1 | B | Normal | 21 | 1730 | 3.00 / 0.57 / 2.07 / 1.20 |
| 2 | B | Normal | 21 | 1750 | 3.00 / 1.07 / 1.23 / 1.01 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.08 / 0.28 / 0.24 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.16 / 0.30 / 0.42 |
| 5 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.07 / 0.32 |
| 6 | Normal | Normal | 0 | 1750 | 3.00 / 0.09 / 0.20 / 0.38 |
| 7 | Normal | Normal | 0 | 1750 | 3.00 / 0.25 / 0.11 / 0.15 |