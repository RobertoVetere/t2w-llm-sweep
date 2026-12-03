# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true B, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.06, 0.14]. Envelope peaks: 3.50 Hz (0.420x shaft, 3.2x median), 8.25 Hz (0.990x shaft, 4.8x median), 16.50 Hz (1.980x shaft, 2.8x median), 34.50 Hz (4.140x shaft, 3.2x median), 39.75 Hz (4.770x shaft, 2.8x median), 41.75 Hz (5.010x shaft, 3.7x median), 42.50 Hz (5.100x shaft, 3.2x median), 51.50 Hz (6.180x shaft, 8.6x median), 88.25 Hz (10.590x shaft, 3.1x median), 91.50 Hz (10.980x shaft, 3.4x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.03]. Envelope peaks: 17.00 Hz (2.040x shaft, 2.3x median), 25.00 Hz (3.000x shaft, 4.2x median), 26.25 Hz (3.150x shaft, 2.6x median), 52.25 Hz (6.270x shaft, 3.3x median), 68.25 Hz (8.190x shaft, 2.3x median), 76.25 Hz (9.150x shaft, 2.9x median), 80.50 Hz (9.660x shaft, 2.7x median), 84.50 Hz (10.140x shaft, 2.6x median), 85.50 Hz (10.260x shaft, 2.4x median), 93.00 Hz (11.160x shaft, 2.8x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.05, 0.03]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.7x median), 8.25 Hz (0.990x shaft, 5.2x median), 25.00 Hz (3.000x shaft, 2.5x median), 40.50 Hz (4.860x shaft, 3.3x median), 51.25 Hz (6.150x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.9x median), 65.50 Hz (7.860x shaft, 3.0x median), 76.00 Hz (9.120x shaft, 2.5x median), 82.25 Hz (9.870x shaft, 2.5x median), 90.00 Hz (10.800x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.04, 0.03]. Envelope peaks: 2.00 Hz (0.240x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 3.8x median), 25.00 Hz (3.000x shaft, 2.7x median), 32.25 Hz (3.870x shaft, 3.4x median), 61.75 Hz (7.410x shaft, 2.6x median), 65.50 Hz (7.860x shaft, 3.4x median), 67.75 Hz (8.130x shaft, 2.5x median), 70.75 Hz (8.490x shaft, 2.6x median), 80.25 Hz (9.630x shaft, 2.8x median), 99.25 Hz (11.910x shaft, 2.5x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.03]. Envelope peaks: 31.00 Hz (3.720x shaft, 2.1x median), 33.25 Hz (3.990x shaft, 2.1x median), 44.75 Hz (5.370x shaft, 2.4x median), 47.75 Hz (5.730x shaft, 2.2x median), 51.00 Hz (6.120x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 2.1x median), 57.50 Hz (6.900x shaft, 2.1x median), 63.00 Hz (7.560x shaft, 2.4x median), 78.75 Hz (9.450x shaft, 2.1x median), 95.00 Hz (11.400x shaft, 2.4x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.02]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.4x median), 25.00 Hz (3.000x shaft, 4.6x median), 28.00 Hz (3.360x shaft, 2.4x median), 29.25 Hz (3.510x shaft, 3.0x median), 54.25 Hz (6.510x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 2.7x median), 68.00 Hz (8.160x shaft, 3.2x median), 73.50 Hz (8.820x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.5x median)
