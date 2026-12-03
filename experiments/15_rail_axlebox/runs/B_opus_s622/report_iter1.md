# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 0 | 0 | 1 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true B, 500 rpm, predicted B, logits [6.00, 0.83, 33.10, 32.10]. Envelope peaks: 3.50 Hz (0.420x shaft, 3.2x median), 8.25 Hz (0.990x shaft, 4.8x median), 16.50 Hz (1.980x shaft, 2.8x median), 34.50 Hz (4.140x shaft, 3.2x median), 39.75 Hz (4.770x shaft, 2.8x median), 41.75 Hz (5.010x shaft, 3.7x median), 42.50 Hz (5.100x shaft, 3.2x median), 51.50 Hz (6.180x shaft, 8.6x median), 88.25 Hz (10.590x shaft, 3.1x median), 91.50 Hz (10.980x shaft, 3.4x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [6.00, 1.51, 2.35, 0.58]. Envelope peaks: 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 2.8x median), 35.00 Hz (4.200x shaft, 2.9x median), 38.75 Hz (4.650x shaft, 2.7x median), 48.75 Hz (5.850x shaft, 3.2x median), 51.25 Hz (6.150x shaft, 2.8x median), 57.00 Hz (6.840x shaft, 2.6x median), 59.00 Hz (7.080x shaft, 2.6x median), 82.00 Hz (9.840x shaft, 3.1x median), 84.50 Hz (10.140x shaft, 2.8x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [6.00, 4.76, 1.81, 0.47]. Envelope peaks: 8.25 Hz (0.990x shaft, 5.8x median), 23.75 Hz (2.850x shaft, 2.4x median), 33.00 Hz (3.960x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 3.2x median), 65.50 Hz (7.860x shaft, 2.3x median), 75.75 Hz (9.090x shaft, 2.9x median), 76.25 Hz (9.150x shaft, 3.0x median), 82.00 Hz (9.840x shaft, 2.6x median), 84.50 Hz (10.140x shaft, 2.3x median), 86.50 Hz (10.380x shaft, 2.4x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [6.00, 2.11, 2.91, -0.01]. Envelope peaks: 3.75 Hz (0.450x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 3.9x median), 40.50 Hz (4.860x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.6x median), 59.75 Hz (7.170x shaft, 3.6x median), 76.25 Hz (9.150x shaft, 2.9x median), 84.75 Hz (10.170x shaft, 3.1x median), 90.50 Hz (10.860x shaft, 2.2x median), 92.75 Hz (11.130x shaft, 2.7x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [6.00, 2.49, 3.32, 0.46]. Envelope peaks: 3.25 Hz (0.390x shaft, 2.1x median), 10.25 Hz (1.230x shaft, 2.9x median), 14.50 Hz (1.740x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.7x median), 28.50 Hz (3.420x shaft, 2.3x median), 41.75 Hz (5.010x shaft, 2.1x median), 71.50 Hz (8.580x shaft, 2.4x median), 75.00 Hz (9.000x shaft, 2.7x median), 91.00 Hz (10.920x shaft, 2.1x median), 97.75 Hz (11.730x shaft, 2.3x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [6.00, 0.48, 1.01, 1.37]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)
