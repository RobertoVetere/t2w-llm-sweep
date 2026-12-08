# 16 · The single error, with nothing announced

An independent review found that in experiment 11 the agents were **told** which detector was missing (in the prompt,
in the code header and through a constant logit), and that the twin outer-race template was still in the code to copy.
This experiment repeats the inner-race task with **both** race templates removed silently and a neutral prompt, and adds
the ablation the reviewer asked for: the same workshop report **without** the faulty window (C0) versus **with** it (C1).
10 draws per condition, Claude Opus 5.5. The full original network (v1) is reported as a reference in every table.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [make_silent.py](make_silent.py) · [silent_v0.py](silent_v0.py) ·
[harness16.py](harness16.py) · [PROMPT.md](PROMPT.md)

**Result (8 Dec 2026, 20 agents):** all 20 agents found on their own that the race detectors were missing, and the repair
matches experiment 11 (CWRU 65.3, new machines 67.2), beats every rival in 10/10 draws and beats the full original
network (+5.9 / +17.7). Without the faulty window (C0) the agent does almost as well (62.2 / 61.7): what drives the
repair is knowing *which* fault was missed, not the example. Details: [RESULTADOS.md](RESULTADOS.md) (Spanish).
