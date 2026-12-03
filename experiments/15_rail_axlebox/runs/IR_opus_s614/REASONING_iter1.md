# REASONING iter1

## What I observed
1. **The fault is plainly visible.** I computed a 4 s Hilbert envelope spectrum of case 0 in six bands from 0.5 to 20 kHz.
   BPFI (8.81x = 73.5 Hz) sits 18-34x above the median in every band. BPFI-1x and BPFI+1x are 13-30x, 2xBPFI is 9-20x and
   1x/2x/3x are 20-40x. This is the classic inner-race signature: the defect turns with the shaft through the load zone,
   so its impact train is amplitude-modulated at 1x. In the healthy cases no fault line goes above about 4x median.
2. **Why v1 missed it: the LayerNorm eps.** Inside v1, the largest z-score of the envelope spectrum on case 0 was about 1.2
   and BPFI got 0.8. v1 does its z-score with `nn.LayerNorm(eps=1e-5)`, and that eps is added to the variance. v1 was
   written for a motor at 1800 rpm with signals of about 0.1-1 g. This axlebox at 500 rpm gives an RMS of 0.004-0.012, so
   the envelope-spectrum variance is about 1e-8, far below eps. Every z-score gets squashed towards 0, so no fault score
   can ever reach TAU=3. Fault detection was effectively off at this amplitude. A synthetic check agrees: given these
   amplitudes, v1 detects no fault of any class at any speed.
3. **Secondary problems.**
   (a) 0.5 s chunks give 2 Hz resolution. At 200-500 rpm (fr = 3.3-8.3 Hz) that cannot separate a line from its +-1x
       sidebands, or BPFO (6.19x) from IR sidebands at 5.81x/6.81x.
   (b) Mean/std z-scores get inflated by the fault's own comb of lines. On case 0, std was 2.7x the median.
   (c) Template collisions for this geometry: 4xBSF = 10.80x lies on the IR sideband BPFI+2 = 10.81x, and
       3xBPFO = 18.56x lies on 2xBPFI+1 = 18.63x. With correct scaling, the IR case would also have raised B and OR.
   (d) The envelope rate is 1500 Hz with a 600 Hz grid. At 2000 rpm 3xBPFI is out of range, and v1 even crashes
       building templates for the FAG geometry at 2000 rpm.
   (e) The healthy windows contain big sporadic shocks (kurtosis up to 1000 in the high bands, probably track or joint
       impacts) and 1x/3x shaft lines.

## What I changed (`iter1.py`)
- **Scale invariance.** Each window is divided by its RMS. The z-score is computed explicitly and its floor is *relative*
  (1e-3 x median), never an absolute eps. Diagnosis now depends on spectral shape, not on sensor gain or speed-dependent
  level.
- **Robust z-score.** I use the median and 1.4826*MAD of a background band from 0.5x to the highest template line + 1x.
  The fault's own comb no longer hides itself. TAU = 3 keeps v1's meaning of 3 sigma.
- **Averaged envelope spectrum, segments in shaft revolutions.**
  - Envelope at 3000 Hz (pool 16).
  - Segment length is 16 revolutions (capped at 4 s), Hann window, 50 % overlap, magnitudes averaged.
  - The Hann main lobe is then +-0.125x, enough to separate lines >= 0.3x apart, and averaging lowers the noise-floor
    variance.
  - Since segments are counted in revolutions, the network works in **orders**: at 240-2000 rpm it is the same network.
    Below 240 rpm it uses the whole 4 s with a single segment.
- **Tolerance slots of +-(1.5 % + 1 bin).** The 1.5 % covers rolling-element slip and speed error. The IR line in case 0
  sits +0.4 % high.
- **Look-elsewhere correction.** Each slot takes the max of n bins. Noise alone gives about sqrt(2 ln n), so that value is
  subtracted (as the `harm` bias). Without it the healthy fault scores were 2-2.6, too close to TAU. With it they are -0.6
  to 1.2.
- **Templates (all from `fault_orders()`).**
  - IR: BPFI (1), 2xBPFI (1/2), 3xBPFI (1/3), BPFI-1x (1/2), BPFI+1x (1/2).
  - B: 2xBSF (1), BSF (1/2), 4xBSF (1/2).
  - OR: BPFO (1), 2xBPFO (1/2), 3xBPFO (1/3).
  - 1/h weights reflect finite burst duration and modulation. v1 gave 3xBPFI full weight, but here it is weak.
- **Geometry-generic collision guard.** A secondary line is dropped if its slot overlaps a line of another fault
  mechanism: the IR comb h*BPFI+-0..2x, B lines BSF/2/4/6xBSF with FTF sidebands, or the OR comb. The primary line of each
  class is always kept. For the FAG 22205 this drops 4xBSF and 3xBPFO, as intended.
- **Unchanged from v1:** the band-pass filter bank, the max over bands, and the head (Normal = TAU, fault = score).

## Expected result on these cases
Logits at 500 rpm, all 6 correct (balanced accuracy 1.0):
- Case 0: IR = 27.4 vs Normal 3.0. B and OR are below 0.
- Cases 1-5: every fault score is <= 1.2 < 3, so Normal.

## Checks on B/OR preservation (separate scripts in `ana/`, synthetic only; nothing was fitted)
- **Synthetic impulse trains.** IR was modulated at 1x, B at FTF, OR stationary. I added 0.5 % jitter, shocks and a 1x
  line, then ran FAG 22205, SKF 6205 and a cylindrical bearing at 200/500/1000/2000 rpm.
  - iter1 made 0 false alarms on healthy signals and **no confusion between fault classes**.
  - At SNR 0.3 it detects nearly everything. At SNR 0.1 it detects part of the cases.
  - v1, even when given signals scaled to its design amplitude, detects nothing at SNR 0.1 and fails at 2000 rpm on the
    FAG. At 500 rpm SNR 0.3 it is slightly more sensitive than iter1 on a few cases; that is the price of the
    look-elsewhere correction.
- **Wrong assumed speed (200-2000 rpm) on the real healthy cases:** never a false alarm.

## Known limits
- The speed must be right to within about 2 %. With case 0 analysed at 480 or 700 rpm, its rich comb lands on OR/B lines.
- A wheel flat makes a 1x integer comb, which could mimic the IR +-1x sidebands when BPFI is close to an integer order.
  BPFI itself (the primary line) would still have to be present.
