# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, IR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 1 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true IR, 500 rpm, predicted IR, logits [0.00, 1.97, -0.66, -0.58]. Envelope peaks: 8.25 Hz (0.990x shaft, 42.5x median), 16.75 Hz (2.010x shaft, 27.1x median), 25.00 Hz (3.000x shaft, 16.5x median), 48.75 Hz (5.850x shaft, 9.6x median), 57.00 Hz (6.840x shaft, 18.4x median), 65.50 Hz (7.860x shaft, 29.0x median), 73.75 Hz (8.850x shaft, 39.6x median), 82.00 Hz (9.840x shaft, 33.3x median), 90.50 Hz (10.860x shaft, 23.8x median), 98.75 Hz (11.850x shaft, 13.5x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [0.00, -0.45, -0.54, -0.54]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.4x median), 25.00 Hz (3.000x shaft, 4.6x median), 28.00 Hz (3.360x shaft, 2.4x median), 29.25 Hz (3.510x shaft, 3.0x median), 54.25 Hz (6.510x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 2.7x median), 68.00 Hz (8.160x shaft, 3.2x median), 73.50 Hz (8.820x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.5x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [0.00, -0.62, -0.34, -0.64]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 2.8x median), 24.00 Hz (2.880x shaft, 2.2x median), 33.25 Hz (3.990x shaft, 2.2x median), 43.00 Hz (5.160x shaft, 3.2x median), 48.50 Hz (5.820x shaft, 2.6x median), 61.00 Hz (7.320x shaft, 2.2x median), 66.50 Hz (7.980x shaft, 2.6x median), 67.25 Hz (8.070x shaft, 2.1x median), 83.25 Hz (9.990x shaft, 2.0x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [0.00, -0.58, -0.56, -0.60]. Envelope peaks: 10.25 Hz (1.230x shaft, 2.7x median), 18.25 Hz (2.190x shaft, 2.5x median), 23.00 Hz (2.760x shaft, 2.6x median), 25.00 Hz (3.000x shaft, 6.3x median), 30.00 Hz (3.600x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.7x median), 65.75 Hz (7.890x shaft, 2.9x median), 83.50 Hz (10.020x shaft, 2.5x median), 91.75 Hz (11.010x shaft, 3.1x median), 93.00 Hz (11.160x shaft, 2.9x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [0.00, -0.48, -0.52, -0.37]. Envelope peaks: 2.00 Hz (0.240x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 3.8x median), 25.00 Hz (3.000x shaft, 2.7x median), 32.25 Hz (3.870x shaft, 3.4x median), 61.75 Hz (7.410x shaft, 2.6x median), 65.50 Hz (7.860x shaft, 3.4x median), 67.75 Hz (8.130x shaft, 2.5x median), 70.75 Hz (8.490x shaft, 2.6x median), 80.25 Hz (9.630x shaft, 2.8x median), 99.25 Hz (11.910x shaft, 2.5x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [0.00, -0.58, -0.66, -0.58]. Envelope peaks: 3.00 Hz (0.360x shaft, 2.2x median), 13.75 Hz (1.650x shaft, 2.2x median), 18.00 Hz (2.160x shaft, 2.3x median), 31.75 Hz (3.810x shaft, 2.5x median), 33.25 Hz (3.990x shaft, 2.6x median), 40.00 Hz (4.800x shaft, 2.4x median), 48.75 Hz (5.850x shaft, 2.5x median), 73.25 Hz (8.790x shaft, 2.3x median), 76.50 Hz (9.180x shaft, 2.5x median), 87.00 Hz (10.440x shaft, 2.4x median)
