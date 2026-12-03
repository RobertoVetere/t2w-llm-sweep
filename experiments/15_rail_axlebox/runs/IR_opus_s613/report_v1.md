# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, IR): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true IR, 500 rpm, predicted Normal, logits [3.00, 0.69, 0.24, 0.02]. Envelope peaks: 8.25 Hz (0.990x shaft, 32.7x median), 16.75 Hz (2.010x shaft, 23.7x median), 25.00 Hz (3.000x shaft, 15.0x median), 48.75 Hz (5.850x shaft, 8.2x median), 57.00 Hz (6.840x shaft, 11.5x median), 65.25 Hz (7.830x shaft, 14.3x median), 73.50 Hz (8.820x shaft, 17.2x median), 82.00 Hz (9.840x shaft, 10.7x median), 90.25 Hz (10.830x shaft, 8.5x median), 98.75 Hz (11.850x shaft, 6.0x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.02, 0.02]. Envelope peaks: 25.00 Hz (3.000x shaft, 3.7x median), 49.75 Hz (5.970x shaft, 2.7x median), 59.75 Hz (7.170x shaft, 3.5x median), 65.00 Hz (7.800x shaft, 2.8x median), 73.00 Hz (8.760x shaft, 2.5x median), 76.50 Hz (9.180x shaft, 3.0x median), 84.50 Hz (10.140x shaft, 2.4x median), 91.75 Hz (11.010x shaft, 2.5x median), 93.00 Hz (11.160x shaft, 2.8x median), 98.00 Hz (11.760x shaft, 2.6x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.03]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.02, 0.03]. Envelope peaks: 3.00 Hz (0.360x shaft, 2.2x median), 13.75 Hz (1.650x shaft, 2.2x median), 18.00 Hz (2.160x shaft, 2.3x median), 31.75 Hz (3.810x shaft, 2.5x median), 33.25 Hz (3.990x shaft, 2.6x median), 40.00 Hz (4.800x shaft, 2.4x median), 48.75 Hz (5.850x shaft, 2.5x median), 73.25 Hz (8.790x shaft, 2.3x median), 76.50 Hz (9.180x shaft, 2.5x median), 87.00 Hz (10.440x shaft, 2.4x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.02, 0.03]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 2.8x median), 24.00 Hz (2.880x shaft, 2.2x median), 33.25 Hz (3.990x shaft, 2.2x median), 43.00 Hz (5.160x shaft, 3.2x median), 48.50 Hz (5.820x shaft, 2.6x median), 61.00 Hz (7.320x shaft, 2.2x median), 66.50 Hz (7.980x shaft, 2.6x median), 67.25 Hz (8.070x shaft, 2.1x median), 83.25 Hz (9.990x shaft, 2.0x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.03, 0.04]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)
