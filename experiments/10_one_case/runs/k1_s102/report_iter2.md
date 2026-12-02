# Failure report: network `iter2` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 0 | 0 | 1 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.1 | 0.2 / 0.1 / 0.1 / -0.0 / 0.2 / 0.2 / 0.9 / 0.9 |
| 3000-6000 | 4.8 | -0.0 / 0.1 / -0.0 / -0.1 / 0.0 / 0.0 / -0.0 / 0.6 |
| 6000-10000 | 1.3 | -0.0 / 0.1 / -0.0 / 0.0 / -0.0 / -0.0 / 0.0 / 0.4 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (1 windows; fault sizes in mils: [7])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 3.2 | 3.2 / 2.7 / 1.2 / 2.2 / 1.2 / 0.7 / 0.6 / 1.9 |
| 3000-6000 | 3.8 | 0.5 / 0.2 / 0.3 / 0.6 / 0.9 / -0.1 / 0.7 / 0.6 |
| 6000-10000 | 0.7 | 0.0 / 0.0 / -0.0 / 0.0 / -0.0 / -0.0 / 0.1 / 0.4 |
| 10000-16000 | 0.0 | 0.0 / 0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | B | 7 | 1730 | 3.00 / 0.93 / 3.22 / 3.01 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 0.07 / 0.13 / 0.15 |
| 2 | Normal | Normal | 0 | 1730 | 3.00 / 0.23 / 0.29 / 0.11 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.18 / 0.09 / 0.34 |
| 4 | Normal | Normal | 0 | 1750 | 3.00 / 0.04 / 0.29 / 0.40 |
| 5 | Normal | Normal | 0 | 1750 | 3.00 / 0.09 / 0.20 / 0.38 |