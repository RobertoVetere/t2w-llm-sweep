# REASONING iter1

## What I observed
- The 5 cases are all healthy (Normal), 1730-1750 rpm. v1 gets 5/5 and its fault scores are tiny
  (B logit at most 0.29 against Normal = TAU = 3). The report gives z ~ 0.1 at BSF and 2xBSF and a
  per-band maximum z of at most 4.2 anywhere in the 5-600 Hz envelope spectrum (noisiest band).
- The field miss was a ball fault reported as something other than B. Recording lost, so the cause
  has to be found from how v1 scores B:
  `B = (1*z(2xBSF) + 1*z(4xBSF) + 0.5*z(BSF)) / 2.5`, which must reach TAU = 3.
  This assumes a full harmonic series. A ball defect does not produce one reliably: the ball spins
  about a wandering axis, the defect touches the races only part of the time, and the ball goes in and out
  of the load zone with the cage (FTF modulation). The spectrum often shows one clear ball line
  (typically 2xBSF, sometimes BSF) and little else. With the v1 average, a lone 2xBSF line needs
  z >= 7.5, and a lone BSF line needs z >= 15. That is the most likely way a real ball fault scored
  below TAU.
- Ball motion also slips more than race passage (the ball skids about its own axis), and v1 searches only
  +-1 % + 1 Hz around each line.

## What I changed (`iter1.py`, class `Net(rpm)`)
- The front end, the IR and OR scores, the Normal constant and the head are v1's, reused unchanged (`HandNet`).
- B score = max(v1 B mean, W_SINGLE * z of the strongest *clean* ball line):
  - Candidate ball lines, all built from `fault_orders()`: k*BSF (k = 1..6), and 2xBSF +- FTF and
    4xBSF +- FTF (cage sidebands).
  - Search window: +-(SLIP_B * f + 1 Hz) with SLIP_B = 2 %, the upper end of the usual 1-2 % rolling
    slip, plus the 1 Hz grid step.
  - A candidate counts as "clean" only if no IR line (n*BPFI, n*BPFI +- 1x), OR line (n*BPFO), shaft
    harmonic (n*fr) or FTF line can reach its window. Each foreign line gets its own uncertainty: 1 % + 1 Hz
    for race lines, 1 Hz for speed-locked lines. The separation must also exceed 1/T = 2 Hz, the -6 dB
    point of the Hann main lobe, so leakage reaches the window at no more than half amplitude.
    This is computed at construction from the geometry and the rpm. For the 6205 at 1730-1797 rpm
    it keeps BSF and 2xBSF. It drops 3xBSF (near 2xBPFO), 4xBSF (near 2xBPFI-1x), 5xBSF and 6xBSF
    (near IR/OR harmonics), and all FTF sidebands (near BPFI-1x or shaft harmonics). On another bearing
    the choice is redone automatically.
  - W_SINGLE = 1/1.5. One line must reach z >= 1.5*TAU = 4.5. That is above the largest noise peak a
    healthy envelope band shows anywhere across ~600 bins (<= 4.2 in the v1 report), and the ball
    windows contain far fewer bins. A full series still goes through the unchanged v1 path.
- Why IR/OR are preserved: their scores are unchanged. The B score can only go up, and only from lines that
  no IR, OR or shaft line can reach, except at under half amplitude. A foreign line would need
  z >= 9 to push the lone-ball channel past TAU, and its own class would score higher first.

## Checks (separate scripts, not used to set any weight)
- `analyse_iter1.py`: on the 5 healthy cases, iter1 logits match v1 except B rises slightly (max 0.55 vs 0.29,
  i.e. clean ball-line z <= 0.83). Normal (3.0) still wins with a large margin.
- `sim_iter1.py` and inline variants: these add simulated impact trains (4 kHz resonance) to the
  healthy windows. For simulated IR and OR faults across 5 amplitudes, 2 jitters and 5 windows
  (100 runs), iter1 and v1 agree in every run. For simulated ball faults with jittered, cage-modulated
  impacts, iter1 reports B in several windows where v1 said Normal, and never the other way round.

## Expected result on these cases
All 5 Normal windows are classified Normal (balanced accuracy 1.00, same as v1, no false alarms).
There is no ball-fault recording to verify the fix itself. The change makes B detectable when the
spectrum has a single strong 2xBSF or BSF line, which is the pattern v1 structurally missed.
