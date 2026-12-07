"""Builds the deployed network of experiment 16 (see PROTOCOL.md): v1 from experiment 01 with the inner-race (IR) and
outer-race (OR) templates removed SILENTLY. Unlike experiment 11 there is no note, no comment and no constant logit:
the IR and OR logits are computed by the same head as the others and simply never exceed the Normal threshold.
Output: silent_v0.py, self-contained, same interface as handnet.py (HandNet, fault_orders, ...)."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "01_cwru_zero_data", "handnet.py")).read()


def make():
    s = SRC
    s, n1 = re.subn(r'\n        "(IR|OR)":\s*\[[^\n]*\],', '', s)                 # template lines
    s = s.replace('for c in ["IR", "B", "OR"]:', 'for c in ["B"]:')
    s = s.replace("for c, hw in enumerate(harm_w):", "for c, hw in zip([1], harm_w):")
    assert n1 == 2 and s.count('"IR":') == 0 and s.count('"OR":') == 0 and 'for c in ["B"]:' in s and "zip([1]" in s
    open(os.path.join(HERE, "silent_v0.py"), "w").write(s)


if __name__ == "__main__":
    make(); print("ok")
