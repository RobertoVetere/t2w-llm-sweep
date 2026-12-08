# 21 · Can small and non-Anthropic models read the failure manual?

Experiment 20 showed that Claude Opus and Sonnet predict which LLM-written networks will fail by reading their
authors' notes. This experiment asks whether the information is in the notes themselves: the same test with
Qwen3.8-27B, Gemma 4 E4B and Qwen3-4B as predictors, one call per network, no tools.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [predict_21.py](predict_21.py)

**Result (8 Dec 2026):** not confirmed. With one call per network, Qwen3.8-27B, Gemma 4 E4B and Qwen3-4B reach
0.54-0.61 within machine × outcome (own notes) against 0.51-0.56 (another network's notes); none of the three
differences is significant (Qwen3.8-27B +0.10, CI −0.02 to 0.25). The setup differs from experiment 20, where the
Claude predictors saw all 35 networks at once and wrote scripts, so size or vendor cannot be separated from setup.
Details: [RESULTADOS.md](RESULTADOS.md) (Spanish).
