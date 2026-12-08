# 19 · Do LLM-written networks predict their own failures?

Every agent of experiments 16 and 18 wrote, next to its network, the risks it saw — before anyone evaluated the network
outside CWRU. This experiment tests whether that written "failure manual" predicts the network's real failures on five
machines from other laboratories. Three blind predictors translate text into probabilities: with the author's own
manual (A), with another network's manual (B, shuffled) and with no manual (C).

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [machines.md](machines.md) · [truth_19.py](truth_19.py) ·
[score_19.py](score_19.py)
