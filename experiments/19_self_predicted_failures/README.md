# 19 · Do LLM-written networks predict their own failures?

Every agent of experiments 16 and 18 wrote, next to its network, the risks it saw — before anyone evaluated the network
outside CWRU. This experiment tests whether that written "failure manual" predicts the network's real failures on five
machines from other laboratories. Three blind predictors translate text into probabilities: with the author's own
manual (A), with another network's manual (B, shuffled) and with no manual (C).

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [machines.md](machines.md) · [truth_19.py](truth_19.py) ·
[score_19.py](score_19.py)

**Result (8 Dec 2026):** predictions were committed before the ground truth existed. On the five new machines the
forecasts using each network's own notes reach AUC 0.864, against 0.829 with another network's notes and 0.830 with no
notes. All three preregistered hypotheses hold, but the gain is small (+0.03): most of the signal is which machine and
which kind of failure. Exploratory: within each machine × outcome, the author's notes rank which network will fail
(AUC 0.75) where someone else's notes do not (0.45). Details: [RESULTADOS.md](RESULTADOS.md) (Spanish).
