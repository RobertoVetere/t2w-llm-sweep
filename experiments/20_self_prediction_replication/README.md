# 20 · Replication: do LLM-written networks predict their own failures?

Experiment 19 found, in an analysis made after the fact, that a network's own notes say *which* networks will fail on a
given machine. This experiment preregisters that analysis as the main test and runs it on 35 networks never used for
this, written by three LLMs from two vendors (Opus, Sonnet, Qwen), with two predictor models.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [networks_20.py](networks_20.py) · [truth_20.py](truth_20.py) ·
[score_20.py](score_20.py)

**Result (8 Dec 2026):** confirmed. Within each machine × outcome on the five new machines, forecasts from a network's
own notes rank which networks will fail with AUC 0.914 (Opus) and 0.807 (Sonnet); with another network's notes, 0.510
and 0.527; with no notes, 0.720. All three preregistered hypotheses hold, and the effect holds for networks written by
Opus, Sonnet and Qwen. Details: [RESULTADOS.md](RESULTADOS.md) (Spanish).
