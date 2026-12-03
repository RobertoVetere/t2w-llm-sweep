# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, IR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 1 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true IR, 500 rpm, predicted IR, logits [6.91, 54.28, 2.38, -2.18]. Envelope peaks: 8.25 Hz (0.990x shaft, 42.5x median), 16.75 Hz (2.010x shaft, 32.2x median), 25.00 Hz (3.000x shaft, 23.2x median), 33.25 Hz (3.990x shaft, 8.6x median), 41.75 Hz (5.010x shaft, 4.8x median), 57.25 Hz (6.870x shaft, 10.2x median), 65.50 Hz (7.860x shaft, 18.3x median), 73.75 Hz (8.850x shaft, 20.4x median), 82.25 Hz (9.870x shaft, 16.6x median), 90.50 Hz (10.860x shaft, 11.3x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [6.91, -3.27, -2.77, -3.28]. Envelope peaks: 3.75 Hz (0.450x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 3.9x median), 40.50 Hz (4.860x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.6x median), 59.75 Hz (7.170x shaft, 3.6x median), 76.25 Hz (9.150x shaft, 2.9x median), 84.75 Hz (10.170x shaft, 3.1x median), 90.50 Hz (10.860x shaft, 2.2x median), 92.75 Hz (11.130x shaft, 2.7x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [6.91, -1.94, -1.95, -1.18]. Envelope peaks: 2.00 Hz (0.240x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 3.8x median), 25.00 Hz (3.000x shaft, 2.7x median), 32.25 Hz (3.870x shaft, 3.4x median), 61.75 Hz (7.410x shaft, 2.6x median), 65.50 Hz (7.860x shaft, 3.4x median), 67.75 Hz (8.130x shaft, 2.5x median), 70.75 Hz (8.490x shaft, 2.6x median), 80.25 Hz (9.630x shaft, 2.8x median), 99.25 Hz (11.910x shaft, 2.5x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [6.91, -2.91, -0.21, -1.48]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.4x median), 25.00 Hz (3.000x shaft, 4.6x median), 28.00 Hz (3.360x shaft, 2.4x median), 29.25 Hz (3.510x shaft, 3.0x median), 54.25 Hz (6.510x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 2.7x median), 68.00 Hz (8.160x shaft, 3.2x median), 73.50 Hz (8.820x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.5x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [6.91, -2.36, -2.61, 0.92]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.7x median), 8.25 Hz (0.990x shaft, 5.2x median), 25.00 Hz (3.000x shaft, 2.5x median), 40.50 Hz (4.860x shaft, 3.3x median), 51.25 Hz (6.150x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.9x median), 65.50 Hz (7.860x shaft, 3.0x median), 76.00 Hz (9.120x shaft, 2.5x median), 82.25 Hz (9.870x shaft, 2.5x median), 90.00 Hz (10.800x shaft, 2.4x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [6.91, -1.76, -2.45, -2.05]. Envelope peaks: 25.00 Hz (3.000x shaft, 3.7x median), 49.75 Hz (5.970x shaft, 2.7x median), 59.75 Hz (7.170x shaft, 3.5x median), 65.00 Hz (7.800x shaft, 2.8x median), 73.00 Hz (8.760x shaft, 2.5x median), 76.50 Hz (9.180x shaft, 3.0x median), 84.50 Hz (10.140x shaft, 2.4x median), 91.75 Hz (11.010x shaft, 2.5x median), 93.00 Hz (11.160x shaft, 2.8x median), 98.00 Hz (11.760x shaft, 2.6x median)
