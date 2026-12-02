# REASONING iter2

## What I observed (starting from iter1, which was 6/6)
- iter1 got the IR window right, but only just: IR 3.46 against Normal = TAU = 3.00 (margin 0.46).
- Envelope spectrum of the IR window (1-3 kHz band): the top lines are shaft-rate lines (1x z 6.3, 2x 4.1, 3x 3.8)
  and the lower BPFI sideband comb (BPFI-3fr = 2.4x z 4.7, 1.41x, 3.39x). The BPFI carrier itself is only z 3.6. The
  fault's own many lines raise the spectrum's std, so each one has a modest z. iter1 averaged carrier (3.58) and
  sideband (3.24) with L1-normalised weights. An average can never be higher than its strongest line, so the IR score
  could not get above ~3.6 even though two separate lines agree.
- Healthy windows: carrier and sideband slots stay below z 0.41 in every band. The only strong healthy line is ~4x
  shaft (116 Hz, z up to 4.8 in 3-6 kHz), which is far from every IR slot.
- Synthetic probes (`synth_b.py`, `synth_all.py`: impacts plus a 2.5 kHz resonance plus noise, not fitted to anything)
  showed that iter1's IR path picks up 1-2.3 z of leakage from ball faults. Geometry explains it. The cage sidebands
  of the ball line 2xBSF fall within ~3 Hz of the IR slots: 2BSF+2FTF = 5.51x sits next to BPFI = 5.415x, and
  2BSF-FTF = 4.32x sits next to BPFI-fr = 4.415x. Both are inside the ~4 Hz Hann main lobe of a 0.495 s envelope.

## What I changed (IR logit only; the Normal, B and OR rows are still exactly v1's, checked at 4 speeds on random input)
1. **The IR evidence is now combined as a matched filter.** The weights (carrier 1.0, sideband 0.5) are divided by
   their L2 norm instead of their sum. When there is no fault, each z-scored bin has unit variance, and the carrier
   and sideband bins are independent because they are fr apart, well beyond the main lobe. So sum w_i z_i / ||w||_2
   has the same null distribution as a single z. That keeps the false-alarm meaning of TAU = 3 while letting the
   two lines that agree add up (gain 1.5/sqrt(1.25) = 1.34). B and OR keep v1's L1 averaging, as the rules require.
2. **Ball-fault cage sidebands are explained away.** For amplitude modulation a sideband is at most 0.5 x its carrier
   (100 % modulation index). So at most KAPPA = 0.5 * z(2xBSF) of each IR line can be leakage from a ball fault's
   cage sidebands. The IR score now subtracts KAPPA * ReLU(z(2xBSF)), scaled like the IR row. I reuse v1's existing
   2xBSF slot, so I added no new frequency.
   An IR fault puts nothing at 2xBSF: its nearest lines, 5fr and BPFI-fr, are more than 8 Hz away. On the IR window
   the term costs 0.06 in the deciding band.
   A geometry guard switches the term off automatically if, for another bearing or speed, the 2xBSF slot shares bins
   with an IR slot.
- All orders still come from `t2w_base.fault_orders()`, and the tolerance rule is still 1 % + 1 Hz. No threshold was
  tuned on the cases: TAU, the 1.0/0.5 template weights and KAPPA = 0.5 all come from statistics or the AM bound.

## Result on these cases (run with `check2.py`)
| # | true | predicted | logits N/IR/B/OR |
|---|---|---|---|
| 0 | IR | IR | 3.00 / 4.59 / 1.15 / 0.38 |
| 1-5 | Normal | Normal | 3.00 / <= 0.47 / <= 0.31 / <= 0.32 |

I expect 6/6. The IR margin over Normal grows from 0.46 to 1.59, and healthy IR scores stay at or below 0.47, far
below 3.

Synthetic probes (indicative only):
- IR faults: 8.7-11.1.
- Ball faults: still B. IR leakage at or below 2.4, and the leakage now falls to 0.1-0.5 in the strongly
  cage-modulated cases.
- Outer-race faults: still OR (OR score 7-8.7).

## Risks / next steps
- The matched-filter gain also scales leakage. One synthetic outer-race fault with 30 % fr modulation reached
  IR 3.58 (OR was 8.37, so the prediction stayed OR). BPFO+fr = 4.585x is ~5 Hz from BPFI-fr = 4.415x, and
  2BPFO-fr = 6.17x is ~7 Hz from BPFI+fr = 6.415x. Both are at the edge of the main lobe, not inside it as the
  ball sidebands are, so I did not add an OR explain-away term. It would also partly cancel real IR faults, because
  BPFI-2fr is ~5 Hz from BPFO and gives z 0.7 there on the IR window.
  If a real outer-race window with weak BPFO lines is ever classified IR, an OR explain-away term (0.5 * z(BPFO),
  same AM argument) is the next step to take.
- I did not use the 1x shaft line or the BPFI-2fr/-3fr comb. They are not specific to IR: looseness produces 1x,
  and BPFI-3fr lands on BSF.
