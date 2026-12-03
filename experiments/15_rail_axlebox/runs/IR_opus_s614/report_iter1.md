# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, IR): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| IR | 0 | 1 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true IR, 500 rpm, predicted IR, logits [3.00, 27.44, -0.64, -0.30]. Envelope peaks: 8.25 Hz (0.990x shaft, 39.5x median), 16.75 Hz (2.010x shaft, 29.1x median), 25.00 Hz (3.000x shaft, 20.7x median), 48.75 Hz (5.850x shaft, 11.8x median), 57.25 Hz (6.870x shaft, 17.3x median), 65.50 Hz (7.860x shaft, 28.5x median), 73.75 Hz (8.850x shaft, 32.3x median), 82.00 Hz (9.840x shaft, 24.9x median), 90.50 Hz (10.860x shaft, 19.1x median), 98.75 Hz (11.850x shaft, 10.5x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.01, -0.25, 0.43]. Envelope peaks: 3.00 Hz (0.360x shaft, 2.2x median), 13.75 Hz (1.650x shaft, 2.2x median), 18.00 Hz (2.160x shaft, 2.3x median), 31.75 Hz (3.810x shaft, 2.5x median), 33.25 Hz (3.990x shaft, 2.6x median), 40.00 Hz (4.800x shaft, 2.4x median), 48.75 Hz (5.850x shaft, 2.5x median), 73.25 Hz (8.790x shaft, 2.3x median), 76.50 Hz (9.180x shaft, 2.5x median), 87.00 Hz (10.440x shaft, 2.4x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.00, -0.11, 0.67, 0.07]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.0x median), 25.00 Hz (3.000x shaft, 5.4x median), 34.75 Hz (4.170x shaft, 4.2x median), 41.50 Hz (4.980x shaft, 2.8x median), 43.00 Hz (5.160x shaft, 2.6x median), 45.00 Hz (5.400x shaft, 2.9x median), 68.00 Hz (8.160x shaft, 2.7x median), 79.25 Hz (9.510x shaft, 2.5x median), 91.75 Hz (11.010x shaft, 2.7x median), 97.25 Hz (11.670x shaft, 2.6x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.01, -0.22, 1.17]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.7x median), 8.25 Hz (0.990x shaft, 5.2x median), 25.00 Hz (3.000x shaft, 2.5x median), 40.50 Hz (4.860x shaft, 3.3x median), 51.25 Hz (6.150x shaft, 3.1x median), 57.25 Hz (6.870x shaft, 2.9x median), 65.50 Hz (7.860x shaft, 3.0x median), 76.00 Hz (9.120x shaft, 2.5x median), 82.25 Hz (9.870x shaft, 2.5x median), 90.00 Hz (10.800x shaft, 2.4x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.00, -0.22, 0.89, -0.27]. Envelope peaks: 6.25 Hz (0.750x shaft, 2.3x median), 8.25 Hz (0.990x shaft, 2.8x median), 24.00 Hz (2.880x shaft, 2.2x median), 33.25 Hz (3.990x shaft, 2.2x median), 43.00 Hz (5.160x shaft, 3.2x median), 48.50 Hz (5.820x shaft, 2.6x median), 61.00 Hz (7.320x shaft, 2.2x median), 66.50 Hz (7.980x shaft, 2.6x median), 67.25 Hz (8.070x shaft, 2.1x median), 83.25 Hz (9.990x shaft, 2.0x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.00, -0.20, 0.19, 0.47]. Envelope peaks: 8.25 Hz (0.990x shaft, 4.1x median), 25.00 Hz (3.000x shaft, 2.8x median), 35.00 Hz (4.200x shaft, 2.9x median), 38.75 Hz (4.650x shaft, 2.7x median), 48.75 Hz (5.850x shaft, 3.2x median), 51.25 Hz (6.150x shaft, 2.8x median), 57.00 Hz (6.840x shaft, 2.6x median), 59.00 Hz (7.080x shaft, 2.6x median), 82.00 Hz (9.840x shaft, 3.1x median), 84.50 Hz (10.140x shaft, 2.8x median)
