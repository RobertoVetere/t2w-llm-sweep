# 18 · The no-example control on the hard fault (ball)

Experiment 16 found that, for an inner-race fault, giving the agent the faulty window adds almost nothing over the
workshop's one-line description. Inner-race faults have a textbook signature, so this experiment repeats the
*no-example control* on ball faults, which do not: does the example matter when domain knowledge is weak?
5 agents with the example (C1) and 5 without it (C0), Claude Opus 5.5, run one at a time.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [harness18.py](harness18.py) · [eval_18.py](eval_18.py)

**Result (8 Dec 2026, 10 agents):** with the example, ball recall on CWRU goes from 2 % to 47 %; without it, to 19 %
(Normal+ball metric 69.9 vs 59.3, difference +10.6, 95 % CI −0.6 to 21.2: not significant with 5 agents per group). On
the other machines the two are equal (63.7 vs 63.9). Data-driven methods beat the LLM on ball faults on CWRU (~95 vs 70).
Reading with experiment 16: the example adds nothing when the physics is textbook, may help locally when it is not, and
what transfers across machines is the knowledge, not the example. Details: [RESULTADOS.md](RESULTADOS.md) (Spanish).
