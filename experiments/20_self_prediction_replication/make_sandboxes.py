"""Experiment 20: predictor sandboxes /tmp/wsp20/{A,B,C} (A and B are reused by the Sonnet predictors)."""
import os, sys, shutil, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "19_self_predicted_failures"))
import networks_20 as N
from make_sandboxes import OUTCOMES                                   # noqa: E402  (experiment 19, same outcomes)
OUT = "/tmp/wsp20"


def main():
    nets = N.networks(); sh = N.shuffled(); notes = {n: N.notes(p) for n, (_, _, p) in nets.items()}
    outc = OUTCOMES.replace("30 networks", f"{len(nets)} networks")
    for c in "ABC":
        d = os.path.join(OUT, c); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        shutil.copy(os.path.join(HERE, "machines.md"), d); open(os.path.join(d, "OUTCOMES.md"), "w").write(outc)
        if c == "C":
            json.dump({n: {"IR": "inner-race", "OR": "outer-race", "B": "ball"}[t] for n, (t, _, _) in nets.items()},
                      open(os.path.join(d, "tasks.json"), "w"), indent=1)
        else:
            os.makedirs(os.path.join(d, "nets"))
            for n in nets:
                open(os.path.join(d, "nets", f"{n}.md"), "w").write(notes[n if c == "A" else sh[n]])
    print(len(nets), "networks")


if __name__ == "__main__":
    main()
