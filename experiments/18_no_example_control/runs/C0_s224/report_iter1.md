# Failure report: network `iter1` on the 5 cases

Balanced accuracy on these cases (classes present: Normal): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.2 | 0.2 / 0.0 / 0.1 / 0.1 / 0.0 / 0.2 / 1.0 / 0.8 |
| 3000-6000 | 4.6 | -0.0 / -0.0 / -0.1 / -0.1 / 0.1 / 0.0 / 0.3 / 0.4 |
| 6000-10000 | 1.4 | -0.0 / 0.0 / 0.0 / 0.0 / -0.0 / -0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.1 | 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | Normal | Normal | 0 | 1750 | 3.00 / 0.09 / 0.28 / 0.38 |
| 1 | Normal | Normal | 0 | 1730 | 3.00 / 0.05 / 0.33 / 0.34 |
| 2 | Normal | Normal | 0 | 1730 | 3.00 / 0.10 / 0.26 / 0.09 |
| 3 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.82 / 0.12 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.23 / 0.66 / 0.11 |