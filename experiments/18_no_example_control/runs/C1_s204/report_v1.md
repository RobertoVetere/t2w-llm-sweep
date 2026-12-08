# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.0 | 0.1 / 0.3 / 0.1 / -0.1 / 0.1 / 0.1 / 0.9 / 0.7 |
| 3000-6000 | 4.2 | 0.1 / -0.0 / -0.1 / 0.1 / 0.0 / 0.1 / 0.2 / 0.4 |
| 6000-10000 | 1.3 | 0.0 / 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (1 windows; fault sizes in mils: [14])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 4.4 | 0.9 / 0.6 / 0.8 / 0.9 / 2.1 / 3.4 / 3.2 / 2.6 |
| 3000-6000 | 2.6 | 0.2 / 0.1 / 1.3 / 0.9 / 1.2 / 2.5 / 0.9 / 1.8 |
| 6000-10000 | 0.3 | 0.1 / -0.0 / 0.1 / 0.0 / 0.0 / -0.0 / -0.0 / 0.1 |
| 10000-16000 | 0.0 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / -0.0 / 0.1 / 0.1 / 0.1 / 0.0 / 0.1 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 100%, 1x shaft 100%, 2x shaft 0%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | Normal | 14 | 1730 | 3.00 / 0.48 / 1.33 / 0.74 |
| 1 | Normal | Normal | 0 | 1730 | 3.00 / 0.05 / 0.20 / 0.34 |
| 2 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 0.15 / 0.24 |
| 3 | Normal | Normal | 0 | 1750 | 3.00 / 0.08 / 0.02 / 0.08 |
| 4 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.24 / 0.25 |
| 5 | Normal | Normal | 0 | 1750 | 3.00 / 0.01 / 0.22 / 0.26 |