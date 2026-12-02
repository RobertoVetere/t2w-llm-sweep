# Failure report: network `iter2` on the 8 cases

Balanced accuracy on these cases (classes present: Normal, B): 0.67

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 1 | 0 | 1 | 1 |

Reference orders (multiples of shaft speed): BPFO=3.585, 2xBPFO=7.170, BPFI=5.415, BSF=2.357, 2xBSF=4.713, FTF=0.398, 1x shaft=1.000, 2x shaft=2.000


## True class: Normal (5 windows; fault sizes in mils: [0])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 1.3 | 0.3 / 0.1 / 0.1 / -0.0 / -0.0 / 0.2 / 1.0 / 0.8 |
| 3000-6000 | 4.4 | 0.0 / 0.0 / -0.1 / -0.1 / 0.2 / 0.1 / -0.0 / 0.1 |
| 6000-10000 | 1.3 | -0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.0 / 0.1 / 0.2 |
| 10000-16000 | 0.1 | -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / -0.0 / 0.1 / 0.0 |
| 16000-22000 | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / -0.0 / 0.0 / 0.0 / 0.0 |
Windows with a z>3 peak in some band: BPFO 0%, 2xBPFO 0%, BPFI 0%, BSF 0%, 2xBSF 0%, FTF 0%, 1x shaft 0%, 2x shaft 0%

## True class: B (3 windows; fault sizes in mils: [7, 14, 21])
| Band (Hz) | mean max z | z at BPFO / 2xBPFO / BPFI / BSF / 2xBSF / FTF / 1x shaft / 2x shaft |
|---|---|---|
| 1000-3000 | 3.7 | 1.9 / 1.8 / 1.6 / 0.9 / 0.2 / 1.9 / 1.7 / 2.7 |
| 3000-6000 | 4.2 | 0.4 / 1.0 / 0.6 / 1.0 / 0.3 / 2.0 / 1.6 / 1.2 |
| 6000-10000 | 0.4 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| 10000-16000 | 0.1 | 0.0 / -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| 16000-22000 | 0.1 | -0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.1 / 0.1 |
Windows with a z>3 peak in some band: BPFO 33%, 2xBPFO 0%, BPFI 33%, BSF 0%, 2xBSF 0%, FTF 33%, 1x shaft 33%, 2x shaft 33%

## Per window

| # | true | predicted | size | rpm | logits N/IR/B/OR |
|---|---|---|---|---|---|
| 0 | B | Normal | 7 | 1730 | 3.00 / 0.88 / 2.47 / 2.43 |
| 1 | B | B | 14 | 1730 | 3.00 / 0.50 / 3.50 / 1.24 |
| 2 | B | OR | 21 | 1730 | 3.00 / 1.56 / 2.40 / 3.07 |
| 3 | Normal | Normal | 0 | 1750 | 3.00 / 0.08 / 2.53 / 0.08 |
| 4 | Normal | Normal | 0 | 1730 | 3.00 / 0.10 / 2.40 / 0.31 |
| 5 | Normal | Normal | 0 | 1730 | 3.00 / 0.13 / 2.38 / 0.54 |
| 6 | Normal | Normal | 0 | 1750 | 3.00 / 0.19 / 2.57 / 0.27 |
| 7 | Normal | Normal | 0 | 1750 | 3.00 / 0.14 / 2.53 / 0.09 |