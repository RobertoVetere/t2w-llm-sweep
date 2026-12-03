# REASONING iter1

## What I observed
- v1 on case 0 (IR, 500 rpm): the class scores per 0.5 s chunk were only 0.6-0.8 (IR) against the fixed Normal logit
  TAU = 3, so the fault never came close. Healthy cases score ~0.02.
- With an envelope spectrum over the **whole 4 s window** (0.25 Hz resolution), case 0 shows a textbook inner-race
  signature in every band (peak / median of envelope spectrum, band 1-3 kHz): BPFI 23.7, BPFI-1x 23.3, BPFI+1x 17.9,
  2xBPFI 15.4, 3xBPFI 7.2, plus strong 1x/2x shaft lines (load-zone modulation). On the 5 healthy windows every fault
  line is at 1-3.5x the median. Case 0 also has ~3x the RMS of the healthy windows.
- Why v1 missed it:
  1. At 500 rpm the shaft is 8.3 Hz. A 0.5 s chunk has 2 Hz bins and a Hann main lobe of +-4 Hz (+-0.5 orders):
     BPFI, its +-1x sidebands and shaft harmonics smear together. v1 was designed for ~1800 rpm (30 Hz shaft).
  2. v1's background normalisation is a mean/std z-score over 5-600 Hz; the IR comb (dozens of sidebands and shaft
     harmonics) inflates the std itself, so the BPFI line has a small z.
  3. Grid 5-600 Hz in Hz, envelope Nyquist 750 Hz: at 2000 rpm, 3xBPFI (~880 Hz) would alias.
- Geometry coincidence found: on the FAG 22205, **4xBSF = 10.803 orders = BPFI + 2x (10.815)**. v1's B template uses
  4xBSF, so on case 0 its B evidence was 14.5x median: a real IR fault can leak into B. Similarly 3xBPFO (18.555)
  ~ 2xBPFI+1 (18.63).

## What I changed (iter1.py)
- Same front end as v1 (5 band-pass filters +h/-h, ReLU, pair sum = |x|, AvgPool), but envelope decimation 16
  (3 kHz rate) so lines up to 0.35*FENV = 1050 Hz are usable at 2000 rpm.
- One envelope spectrum over the full 4 s window (Hann, DC removed, fixed DFT via torch.fft = fixed cos/sin weights).
- Background = **median** of the envelope spectrum between 0.5 orders and (highest used line + 2 orders), per band.
- Lines expressed in shaft orders from `fault_orders()`; search window +-1 % slip + 1 bin.
- Templates: IR = BPFI, 2xBPFI, 3xBPFI, BPFI+-1x, 2xBPFI+-1x; B = 2xBSF, 4xBSF, BSF, 2xBSF+-FTF; OR = BPFO, 2xBPFO,
  3xBPFO. Carriers weight 1, sidebands/3rd harmonics 0.5.
- **Ambiguity pruning at construction** (geometry- and speed-dependent, so it transfers): a line is dropped if its
  search window overlaps a carrier or +-1x sideband of another class; bins within the Hann main lobe (+-2 bins) of a
  shaft harmonic are removed from the window (line dropped if its centre is there); a line overlapping only a weak
  +-2x BPFI sideband is kept with weight x0.25 (so 4xBSF survives at low weight; dropping everything left the OR class
  of a 6205 at 200 rpm empty).
- Class score = weighted mean of log(clip(peak/median, 1, 10)) (geometric mean ratio; one stray line is capped at
  20 dB and cannot fire a class alone); best band (max over bands); Normal logit = TAU = log(3.5) (comb must stand on
  average ~11 dB above background; max-over-window of Rayleigh noise gives ~2x median, log ~0.7).

## Result on the 6 cases (logits Normal, IR, B, OR)
| case | true | logits | pred |
|---|---|---|---|
| 0 | IR | 1.25, 2.26, 0.83, 0.43 | IR |
| 1-5 | Normal | 1.25, <=0.76, <=0.80, <=0.87 | Normal |

Expected: all 6 correct (balanced accuracy 1.0). Margins: IR 2.26 vs TAU 1.25; worst healthy 0.87 (OR, case 2).

## B / OR preservation (no data, checked by reasoning and synthetic signals)
Synthetic impact trains (resonance 4 kHz, +-1 % jitter, load-zone/cage modulation) on white noise, for the FAG 22205,
SKF 6205 and a 14-roller cylindrical geometry at 200/500/1000/2000 rpm: Normal, IR, B and OR all classified correctly
(script `synth.py`). This is only a sanity check of the mechanics, not evidence about real B/OR signals.

## Risks / for next iteration
- The best healthy class score (0.87, OR) is about 0.4 below TAU; a healthy axlebox with a strong structural line near
  BPFO could approach it.
- The 1x/2x shaft-modulation lines (very strong in case 0) are not used; they also appear on healthy axles (up to 4.6x)
  and with wheel flats / OR looseness, so they are not class-specific.
- No overall-level (RMS) cue is used, deliberately: it is speed-, load- and track-dependent.
