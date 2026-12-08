# 21 · Can small and non-Anthropic models read the failure manual?

Experiment 20 showed that Claude Opus and Sonnet predict which LLM-written networks will fail by reading their
authors' notes. This experiment asks whether the information is in the notes themselves: the same test with
Qwen3.8-27B, Gemma 4 E4B and Qwen3-4B as predictors, one call per network, no tools.

[PROTOCOL.md](PROTOCOL.md) (preregistration, in Spanish) · [predict_21.py](predict_21.py)
