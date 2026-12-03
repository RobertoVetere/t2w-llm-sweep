# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 0 | 0 | 0 | 1 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true OR, 500 rpm, predicted OR, logits [4.00, 2.09, 2.40, 26.55]. Envelope peaks: 7.00 Hz (0.840x shaft, 2.6x median), 25.00 Hz (3.000x shaft, 2.6x median), 34.75 Hz (4.170x shaft, 2.4x median), 43.25 Hz (5.190x shaft, 2.2x median), 50.00 Hz (6.000x shaft, 2.7x median), 51.25 Hz (6.150x shaft, 6.5x median), 52.75 Hz (6.330x shaft, 2.4x median), 58.25 Hz (6.990x shaft, 2.4x median), 91.50 Hz (10.980x shaft, 2.3x median), 92.25 Hz (11.070x shaft, 2.4x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.32, 2.16, 2.51]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.54, 2.59, 2.36]. Envelope peaks: 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 2.8x median), 35.00 Hz (4.200x shaft, 2.9x median), 38.75 Hz (4.650x shaft, 2.7x median), 48.75 Hz (5.850x shaft, 3.2x median), 51.25 Hz (6.150x shaft, 2.8x median), 57.00 Hz (6.840x shaft, 2.6x median), 59.00 Hz (7.080x shaft, 2.6x median), 82.00 Hz (9.840x shaft, 3.1x median), 84.50 Hz (10.140x shaft, 2.8x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.69, 2.16, 3.02]. Envelope peaks: 2.00 Hz (0.240x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 3.8x median), 25.00 Hz (3.000x shaft, 2.7x median), 32.25 Hz (3.870x shaft, 3.4x median), 61.75 Hz (7.410x shaft, 2.6x median), 65.50 Hz (7.860x shaft, 3.4x median), 67.75 Hz (8.130x shaft, 2.5x median), 70.75 Hz (8.490x shaft, 2.6x median), 80.25 Hz (9.630x shaft, 2.8x median), 99.25 Hz (11.910x shaft, 2.5x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.67, 2.20, 2.35]. Envelope peaks: 8.25 Hz (0.990x shaft, 5.8x median), 23.75 Hz (2.850x shaft, 2.4x median), 33.00 Hz (3.960x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 3.2x median), 65.50 Hz (7.860x shaft, 2.3x median), 75.75 Hz (9.090x shaft, 2.9x median), 76.25 Hz (9.150x shaft, 3.0x median), 82.00 Hz (9.840x shaft, 2.6x median), 84.50 Hz (10.140x shaft, 2.3x median), 86.50 Hz (10.380x shaft, 2.4x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.30, 1.91, 2.06]. Envelope peaks: 3.25 Hz (0.390x shaft, 2.1x median), 10.25 Hz (1.230x shaft, 2.9x median), 14.50 Hz (1.740x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.7x median), 28.50 Hz (3.420x shaft, 2.3x median), 41.75 Hz (5.010x shaft, 2.1x median), 71.50 Hz (8.580x shaft, 2.4x median), 75.00 Hz (9.000x shaft, 2.7x median), 91.00 Hz (10.920x shaft, 2.1x median), 97.75 Hz (11.730x shaft, 2.3x median)
