# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 0 | 0 | 0 | 1 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true OR, 500 rpm, predicted OR, logits [8.00, 1.23, 2.53, 635.35]. Envelope peaks: 7.00 Hz (0.840x shaft, 2.6x median), 25.00 Hz (3.000x shaft, 2.6x median), 34.75 Hz (4.170x shaft, 2.4x median), 43.25 Hz (5.190x shaft, 2.2x median), 50.00 Hz (6.000x shaft, 2.7x median), 51.25 Hz (6.150x shaft, 6.5x median), 52.75 Hz (6.330x shaft, 2.4x median), 58.25 Hz (6.990x shaft, 2.4x median), 91.50 Hz (10.980x shaft, 2.3x median), 92.25 Hz (11.070x shaft, 2.4x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [8.00, 1.16, 0.38, 1.02]. Envelope peaks: 3.25 Hz (0.390x shaft, 2.1x median), 10.25 Hz (1.230x shaft, 2.9x median), 14.50 Hz (1.740x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.7x median), 28.50 Hz (3.420x shaft, 2.3x median), 41.75 Hz (5.010x shaft, 2.1x median), 71.50 Hz (8.580x shaft, 2.4x median), 75.00 Hz (9.000x shaft, 2.7x median), 91.00 Hz (10.920x shaft, 2.1x median), 97.75 Hz (11.730x shaft, 2.3x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [8.00, 2.38, 1.57, 1.58]. Envelope peaks: 8.25 Hz (0.990x shaft, 5.8x median), 23.75 Hz (2.850x shaft, 2.4x median), 33.00 Hz (3.960x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 3.2x median), 65.50 Hz (7.860x shaft, 2.3x median), 75.75 Hz (9.090x shaft, 2.9x median), 76.25 Hz (9.150x shaft, 3.0x median), 82.00 Hz (9.840x shaft, 2.6x median), 84.50 Hz (10.140x shaft, 2.3x median), 86.50 Hz (10.380x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [8.00, 1.90, 2.72, 1.83]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [8.00, 1.11, 3.44, 2.13]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [8.00, 2.18, 1.55, 1.55]. Envelope peaks: 3.00 Hz (0.360x shaft, 2.2x median), 13.75 Hz (1.650x shaft, 2.2x median), 18.00 Hz (2.160x shaft, 2.3x median), 31.75 Hz (3.810x shaft, 2.5x median), 33.25 Hz (3.990x shaft, 2.6x median), 40.00 Hz (4.800x shaft, 2.4x median), 48.75 Hz (5.850x shaft, 2.5x median), 73.25 Hz (8.790x shaft, 2.3x median), 76.50 Hz (9.180x shaft, 2.5x median), 87.00 Hz (10.440x shaft, 2.4x median)
