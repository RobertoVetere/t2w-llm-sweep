# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 0 | 0 | 0 | 1 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true OR, 500 rpm, predicted OR, logits [4.00, 2.17, 1.76, 24.41]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.5x median), 10.25 Hz (1.230x shaft, 2.4x median), 44.50 Hz (5.340x shaft, 2.4x median), 51.50 Hz (6.180x shaft, 7.7x median), 59.75 Hz (7.170x shaft, 3.9x median), 70.50 Hz (8.460x shaft, 2.6x median), 76.50 Hz (9.180x shaft, 5.1x median), 78.00 Hz (9.360x shaft, 3.3x median), 87.75 Hz (10.530x shaft, 2.4x median), 95.75 Hz (11.490x shaft, 3.2x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.07, 1.99, 2.35]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.77, 2.44, 2.71]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.7x median), 8.25 Hz (0.990x shaft, 5.2x median), 25.00 Hz (3.000x shaft, 2.5x median), 40.50 Hz (4.860x shaft, 3.3x median), 51.25 Hz (6.150x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.9x median), 65.50 Hz (7.860x shaft, 3.0x median), 76.00 Hz (9.120x shaft, 2.5x median), 82.25 Hz (9.870x shaft, 2.5x median), 90.00 Hz (10.800x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.13, 2.19, 2.35]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.29, 2.06, 2.19]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 2.8x median), 24.00 Hz (2.880x shaft, 2.2x median), 33.25 Hz (3.990x shaft, 2.2x median), 43.00 Hz (5.160x shaft, 3.2x median), 48.50 Hz (5.820x shaft, 2.6x median), 61.00 Hz (7.320x shaft, 2.2x median), 66.50 Hz (7.980x shaft, 2.6x median), 67.25 Hz (8.070x shaft, 2.1x median), 83.25 Hz (9.990x shaft, 2.0x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [4.00, 2.55, 2.00, 2.16]. Envelope peaks: 25.00 Hz (3.000x shaft, 3.7x median), 49.75 Hz (5.970x shaft, 2.7x median), 59.75 Hz (7.170x shaft, 3.5x median), 65.00 Hz (7.800x shaft, 2.8x median), 73.00 Hz (8.760x shaft, 2.5x median), 76.50 Hz (9.180x shaft, 3.0x median), 84.50 Hz (10.140x shaft, 2.4x median), 91.75 Hz (11.010x shaft, 2.5x median), 93.00 Hz (11.160x shaft, 2.8x median), 98.00 Hz (11.760x shaft, 2.6x median)
