# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true B, 500 rpm, predicted Normal, logits [3.00, 0.05, 0.23, 0.10]. Envelope peaks: 3.50 Hz (0.420x shaft, 8.6x median), 6.75 Hz (0.810x shaft, 4.4x median), 10.25 Hz (1.230x shaft, 2.8x median), 45.00 Hz (5.400x shaft, 2.8x median), 51.25 Hz (6.150x shaft, 3.6x median), 87.50 Hz (10.500x shaft, 3.6x median), 88.25 Hz (10.590x shaft, 3.4x median), 90.75 Hz (10.890x shaft, 4.5x median), 91.50 Hz (10.980x shaft, 2.8x median), 94.25 Hz (11.310x shaft, 3.7x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.02]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.0x median), 25.00 Hz (3.000x shaft, 5.4x median), 34.75 Hz (4.170x shaft, 4.2x median), 41.50 Hz (4.980x shaft, 2.8x median), 43.00 Hz (5.160x shaft, 2.6x median), 45.00 Hz (5.400x shaft, 2.9x median), 68.00 Hz (8.160x shaft, 2.7x median), 79.25 Hz (9.510x shaft, 2.5x median), 91.75 Hz (11.010x shaft, 2.7x median), 97.25 Hz (11.670x shaft, 2.6x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.04, 0.04]. Envelope peaks: 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 2.8x median), 35.00 Hz (4.200x shaft, 2.9x median), 38.75 Hz (4.650x shaft, 2.7x median), 48.75 Hz (5.850x shaft, 3.2x median), 51.25 Hz (6.150x shaft, 2.8x median), 57.00 Hz (6.840x shaft, 2.6x median), 59.00 Hz (7.080x shaft, 2.6x median), 82.00 Hz (9.840x shaft, 3.1x median), 84.50 Hz (10.140x shaft, 2.8x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.03, 0.04]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.02, 0.02]. Envelope peaks: 25.00 Hz (3.000x shaft, 3.7x median), 49.75 Hz (5.970x shaft, 2.7x median), 59.75 Hz (7.170x shaft, 3.5x median), 65.00 Hz (7.800x shaft, 2.8x median), 73.00 Hz (8.760x shaft, 2.5x median), 76.50 Hz (9.180x shaft, 3.0x median), 84.50 Hz (10.140x shaft, 2.4x median), 91.75 Hz (11.010x shaft, 2.5x median), 93.00 Hz (11.160x shaft, 2.8x median), 98.00 Hz (11.760x shaft, 2.6x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.03]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)
