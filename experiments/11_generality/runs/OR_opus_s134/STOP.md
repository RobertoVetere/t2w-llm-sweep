# STOP (iteration 2): no further physically justified change

## State
`iter1.py` (v1 plus an OR template built from 1xBPFO with weight 1 and 2xBPFO with weight 0.5, with slots guarded against BPFI/BSF lines) has been accepted. On the 6 cases it scores 6/6 (balanced accuracy 1.0):
- **OR window #0:** OR score 8.41 against TAU = 3.
- **Healthy windows:** OR score between 0.06 and 0.37.

The OR window is detected with a wide margin. The healthy windows stay more than 2.6 z below the threshold. The evidence in these cases does not call for any further change.

## What I checked this iteration (analysis only, `analysis2/synth.py`, not part of any network)
There are no IR or B examples, so I used a physical forward model: impulse trains that excite a 3.5 kHz resonance with an 800 1/s decay and 1 % period jitter, added to the 5 real healthy windows.
- IR: impulses at BPFI, amplitude-modulated at shaft rate.
- B: impulses at 2xBSF, modulated at FTF.
- OR: impulses at BPFO, unmodulated.

Each was run with the true speed at 0 % and ±1 % from the nominal rpm (the speed tolerance v1 assumes).

Results:
- **Strong IR faults (amp 1–3):** all 30 windows give IR. OR score ≤ 0.0.
- **Strong B faults:** all 30 windows give B. OR score ≤ 0.0.
- **OR faults (amp ≥ 0.3):** all 45 windows give OR, with scores from 8.3 to 9.5 at amp 1–3. This holds at ±1 % speed error, so the narrowed 2xBPFO slot (±1.5 Hz) does not lose the comb in practice. 1xBPFO carries 2/3 of the score on its own.
- **Weak faults (amp ≤ 0.1):** all three classes stay Normal, which is v1's existing sensitivity. Weak IR/B at 0.3 is borderline for v1 itself. iter1 did not change that, and the cases contain no IR/B evidence that would justify retuning it.

So the OR detector adds no cross-talk into IR or B, and it holds up within the speed tolerance.

## Changes considered and rejected
- **Add 3xBPFO:** rejected. It sits 0.075 orders from 2xBPFI, so IR faults would vote for OR. The guard would shrink the slot to a single bin anyway.
- **Use the FTF / 2x-shaft lines seen in the OR window (z ≈ 5.2 / 3.5 in 3–6 kHz):** rejected. A stationary outer-race defect has no physical reason to produce cage or shaft lines. These lines are more likely a property of this particular machine or mounting, and they would not transfer to other machines.
- **Lower or raise TAU for OR:** rejected. There is no physical reason to depart from the shared 3-sigma rule, and the margins are already large on both sides.
- **Estimate the true speed from the spectrum, so 2xBPFO can be followed exactly:** this is a real architectural extension. However, the synthetic check shows no failure at ±1 % slip, and nothing in the cases motivates it.

Any further edit would amount to tuning against these 6 windows rather than adding physics. `iter1.py` remains the network to deploy.
