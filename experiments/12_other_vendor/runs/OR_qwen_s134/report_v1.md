# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.3 | 0.1 / 0.2 / 0.2 / -0.0 / 0.1 / 0.1 / 1.1 / 1.0 |
| 3000-6000 | 4.2 | 0.1 / -0.0 / -0.0 / 0.0 / -0.0 / -0.0 / 0.2 / 0.3 |
| 6000-10000 | 1.4 | 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / -0.0 / 0.1 / 0.1 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.0 / 0.1 / 0.1 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: OR (1 windows; fault sizes in mils: [7])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 10.1 | 10.1 / 5.1 / -0.4 / -0.1 / -0.1 / 1.5 / 1.0 / 0.3 |
| 3000-6000 | 7.5 | 7.5 / 0.7 / 0.0 / 0.6 / 0.2 / 5.2 / 1.3 / 3.5 |
| 6000-10000 | 1.6 | 1.6 / 1.3 / 0.2 / 0.1 / -0.1 / -0.1 / 0.2 / 0.1 |
| 10000-16000 | 0.6 | 0.6 / 0.4 / -0.0 / -0.0 / 0.0 / 0.0 / 0.1 / 0.2 |
| 16000-22000 | 0.1 | 0.1 / 0.1 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 100%, 2xBPFO 100%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 100%, 1x shaft 0%, 2x shaft 100%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | OR | Normal | 7 | 1750 | 3.00 / 0.79 / 0.27 / -10.00 |
| 1 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.07 / -10.00 |
| 2 | Normal | Normal | 0 | 1750 | 3.00 / 0.24 / 0.24 / -10.00 |
| 3 | Normal | Normal | 0 | 1730 | 3.00 / 0.05 / 0.20 / -10.00 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.08 / 0.28 / -10.00 |
| 5 | Normal | Normal | 0 | 1730 | 3.00 / 0.10 / 0.11 / -10.00 |