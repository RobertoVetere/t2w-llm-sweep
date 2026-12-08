"""Experiment 21: scores the predictors against the ground truth of experiment 20 (see PROTOCOL.md)."""
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "20_self_prediction_replication"), os.path.join(HERE, "..", "19_self_predicted_failures")]
from score_20 import strat                                            # noqa: E402
from score_19 import NEW, auc, cells                                  # noqa: E402
RNG = np.random.default_rng(0)


def main():
    truth = json.load(open(os.path.join(HERE, "..", "20_self_prediction_replication", "truth.json"))); nets = sorted(truth)
    tags = sorted({os.path.basename(f)[12:-7] for f in glob.glob(os.path.join(HERE, "predictions_*_A.json"))})
    out = {}
    for t in tags:
        if not os.path.exists(os.path.join(HERE, f"predictions_{t}_B.json")): continue
        A, B = (json.load(open(os.path.join(HERE, f"predictions_{t}_{c}.json"))) for c in "AB")
        a, b = strat(truth, A, nets, NEW)[0], strat(truth, B, nets, NEW)[0]
        bs = []
        for _ in range(2000):
            s = list(RNG.choice(nets, len(nets))); bs.append(strat(truth, A, s, NEW)[0] - strat(truth, B, s, NEW)[0])
        out[t] = {"A": a, "B": b, "A-B": a - b, "ci": list(np.nanpercentile(bs, [2.5, 97.5])),
                  "pooled_A": auc(*cells(truth, A, nets, NEW)), "pooled_B": auc(*cells(truth, B, nets, NEW))}
        out[t]["pass"] = bool(out[t]["ci"][0] > 0)
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
