# 16 · The single error, with nothing announced

An independent review found that in experiment 11 the agents were **told** which detector was missing (in the prompt,
in the code header and through a constant logit), and that the twin outer-race template was still in the code to copy.
This experiment repeats the inner-race task with **both** race templates removed silently and a neutral prompt, and adds
the ablation the reviewer asked for: the same workshop report **without** the faulty window (C0) versus **with** it (C1).
10 draws per condition, Claude Opus 5.5. The full original network (v1) is reported as a reference in every table.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [make_silent.py](make_silent.py) · [silent_v0.py](silent_v0.py) ·
[harness16.py](harness16.py) · [PROMPT.md](PROMPT.md)

**Status:** protocol frozen on 7 Dec 2026; no agent launched yet.
