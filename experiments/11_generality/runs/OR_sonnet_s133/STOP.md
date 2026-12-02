# STOP (iter2)

State: iter1 already classifies all 6 cases correctly (5 Normal -> Normal, the OR window -> OR; balanced accuracy 1.00).
There is no remaining error to explain.

The only weakness is the thin OR margin (logit 3.99 vs Normal 3.00). The possible fixes are:
- Lower the OR threshold or raise the BPFO weight. The only evidence is one fault window and 5 healthy ones, so this would be tuning to the cases. It also has no physical basis, because TAU=3 is the same a-priori z threshold used for IR and B.
- Use the shaft lines (1x/2x), which are high in the OR window. Healthy windows also reach 1.4 at 1x, and shaft lines indicate unbalance or misalignment, not an outer-race fault. Using them would break the physical meaning and risk false alarms on other machines.
- Add 3xBPFO. In this window its z is only about -0.3 to 0.4, so there is no supporting evidence, and it would add nothing.

Healthy windows reach at most 0.5 z at BPFO (OR score 0.44 against a threshold of 3), so there is ample room against false alarms. No further change with a physical explanation is supported by the data. I keep iter1 as is.
