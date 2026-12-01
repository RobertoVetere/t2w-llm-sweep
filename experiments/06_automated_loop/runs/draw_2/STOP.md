# STOP — iteration 2 (draw 2)

I made no `iter2.py`. `iter1.py` is still the current network (19/20 cases right, balanced accuracy 0.95).
I could not find a further change that has a physical explanation and does not simply fit these 20 cases.

## What I checked

I wrote two analysis scripts in `analysis/`:
- `a1.py` runs iter1 and prints the evidence for each line and the kurtosis.
- `a2.py` lists the 10 strongest envelope-spectrum peaks in each band, in shaft orders, and labels them against
  the `fault_orders()` families. Its resolution is 4× finer than the network's.

### 1. The only error left is #13 (B, 21 mil, 1730 rpm, called IR). Its signature is fully inner-race.

| Line | #13 | Genuine IR windows #5–#9 |
|---|---|---|
| BPFI | 5.398× (z 5.0) | 5.39–5.41× |
| 2×BPFI | 10.78× (z 6.5) | 10.78–10.83× |
| BPFI−2× | 3.40× (z 3.7–3.8) | present |
| 1× and 3× shaft envelope lines | z 5.7 and 3.9 | present |

These are the same lines the genuine IR windows show.

The ball-specific evidence in #13 is weak:
- 2×BSF has z 2.2.
- FTF has z 1.5.
- There are no FTF sidebands around BSF or 2×BSF.

The 21-mil ball windows that iter1 classifies correctly (#10 and #14) peak at 4.53–4.55×. In #13 that line is
absent.

The only line that differs between #13 and the IR windows is the BPFI−3× sideband (2.40×):
- z 3.4–5.9 in IR windows #5, #7, #8 and #9.
- z 2.5 in #13.
- z 1.1 in IR window #6.

Nothing physical tells me to prefer the 3× sideband over the 1× sideband: which sideband orders dominate depends on
the shape of the load zone, and that is machine-specific. It also fails on #6. Using it would be a fit to #13, not a
physical rule.

The most plausible physical reading is that #13 carries a real inner-race signature. Two candidate causes are
secondary inner-race damage from the faulty ball, or a ball defect that interacts with the inner race only. In both
cases, a frequency-based detector *should* say IR, and forcing "B" would make the network worse on other machines.

### 2. The tight margins cannot be widened without fitting the cases.

| Window | Competing scores |
|---|---|
| #11 | B 3.97 vs OR 3.47 |
| #15 | OR 4.90 vs B 3.79 |
| #8 | IR 5.42 vs B 4.18 |

The natural physical candidate is to confirm a race fault with its 2nd harmonic: add z(2×BPFO) to OR, or
z(2×BPFI) to IR. That helps #15 and #8, but it also raises OR in B window #11. #11 has BPFO at z 3.8 and 2×BPFO at
z 3.1, so it really carries a weak outer-race train. Using the harmonic would move #11 to OR.

The other possible tweaks are the weight of BETA_B, the slip tolerance and the sideband weight. None of them has a
physical value that is better justified than the one iter1 already uses. Picking new values would just mean choosing
numbers that score better on the 20 cases, which the rules forbid.

## Expected result

If iter1 is kept, the result stays at **19/20 (balanced accuracy 0.95)**. #13 stays wrong (called IR), and every
other case is right.

## Notes for whoever continues

- The real way to separate ball faults from secondary race damage needs information that a single 0.5 s window
  cannot provide:
  - **Spin-frequency phase tracking over several seconds.** A ball defect drifts in and out of the load zone at
    FTF, so its lines fade in and out.
  - **Fault-size progression.**
- iter1's main transfer risk is unchanged. Any non-bearing impulsiveness (electrical spikes, looseness, gear mesh
  impacts) is classified as "B". On a new machine, check the kurtosis gate against a known-healthy recording first.
