# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 0 | 0 | 0 | 1 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true OR, 500 rpm, predicted OR, logits [1.00, 0.47, 0.04, 14.92]. Envelope peaks: 25.00 Hz (3.000x shaft, 10.4x median), 26.25 Hz (3.150x shaft, 5.5x median), 51.25 Hz (6.150x shaft, 12.3x median), 54.75 Hz (6.570x shaft, 2.6x median), 59.50 Hz (7.140x shaft, 3.3x median), 66.75 Hz (8.010x shaft, 2.8x median), 76.00 Hz (9.120x shaft, 3.3x median), 77.50 Hz (9.300x shaft, 4.2x median), 84.50 Hz (10.140x shaft, 5.0x median), 94.25 Hz (11.310x shaft, 2.8x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [1.00, 0.12, 0.21, 0.31]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 2.8x median), 24.00 Hz (2.880x shaft, 2.2x median), 33.25 Hz (3.990x shaft, 2.2x median), 43.00 Hz (5.160x shaft, 3.2x median), 48.50 Hz (5.820x shaft, 2.6x median), 61.00 Hz (7.320x shaft, 2.2x median), 66.50 Hz (7.980x shaft, 2.6x median), 67.25 Hz (8.070x shaft, 2.1x median), 83.25 Hz (9.990x shaft, 2.0x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [1.00, 0.18, 0.24, 0.24]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [1.00, 0.24, 0.17, 0.15]. Envelope peaks: 25.00 Hz (3.000x shaft, 3.7x median), 49.75 Hz (5.970x shaft, 2.7x median), 59.75 Hz (7.170x shaft, 3.5x median), 65.00 Hz (7.800x shaft, 2.8x median), 73.00 Hz (8.760x shaft, 2.5x median), 76.50 Hz (9.180x shaft, 3.0x median), 84.50 Hz (10.140x shaft, 2.4x median), 91.75 Hz (11.010x shaft, 2.5x median), 93.00 Hz (11.160x shaft, 2.8x median), 98.00 Hz (11.760x shaft, 2.6x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [1.00, 0.10, -0.03, 0.11]. Envelope peaks: 3.25 Hz (0.390x shaft, 2.1x median), 10.25 Hz (1.230x shaft, 2.9x median), 14.50 Hz (1.740x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.7x median), 28.50 Hz (3.420x shaft, 2.3x median), 41.75 Hz (5.010x shaft, 2.1x median), 71.50 Hz (8.580x shaft, 2.4x median), 75.00 Hz (9.000x shaft, 2.7x median), 91.00 Hz (10.920x shaft, 2.1x median), 97.75 Hz (11.730x shaft, 2.3x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [1.00, 0.34, 0.72, 0.25]. Envelope peaks: 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 2.8x median), 35.00 Hz (4.200x shaft, 2.9x median), 38.75 Hz (4.650x shaft, 2.7x median), 48.75 Hz (5.850x shaft, 3.2x median), 51.25 Hz (6.150x shaft, 2.8x median), 57.00 Hz (6.840x shaft, 2.6x median), 59.00 Hz (7.080x shaft, 2.6x median), 82.00 Hz (9.840x shaft, 3.1x median), 84.50 Hz (10.140x shaft, 2.8x median)
