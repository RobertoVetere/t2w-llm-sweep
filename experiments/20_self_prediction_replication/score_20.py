"""Experiment 20: scores the predictors (see PROTOCOL.md). Primary: mean AUC within each machine x outcome on T2-T6.
predictions_<predictor>.json with predictor in {opus_A, opus_B, opus_C, sonnet_A, sonnet_B}."""
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "19_self_predicted_failures"))
from score_19 import auc, cells, NEW                                  # noqa: E402
RNG = np.random.default_rng(0)


def strat(truth, pred, nets, machines):
    vals = []
    for m in machines:
        for o in sorted({o for n in nets for o in truth[n][m]}):
            y = [truth[n][m][o] for n in nets if o in truth[n][m]]
            s = [float(pred[n][m].get(o, 0.5)) for n in nets if o in truth[n][m]]
            a = auc(y, s)
            if not np.isnan(a): vals.append(a)
    return float(np.mean(vals)), len(vals)


def main():
    truth = json.load(open(os.path.join(HERE, "truth.json"))); nets = sorted(truth)
    P = {os.path.basename(f)[12:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "predictions_*.json")))}
    out = {}
    for label, machines in (("new_T2_T6", NEW), ("T1", ["T1_cwru_test2"])):
        R = {k: {"strat_auc": strat(truth, p, nets, machines)[0], "strata": strat(truth, p, nets, machines)[1],
                 "pooled_auc": auc(*cells(truth, p, nets, machines))} for k, p in P.items()}
        B = {k: [] for k in P}; Bp = {k: [] for k in P}
        for _ in range(2000):
            b = list(RNG.choice(nets, len(nets)))
            for k, p in P.items():
                B[k].append(strat(truth, p, b, machines)[0]); Bp[k].append(auc(*cells(truth, p, b, machines)))
        for k in P:
            R[k]["strat_ci"] = list(np.nanpercentile(B[k], [2.5, 97.5])); R[k]["pooled_ci"] = list(np.nanpercentile(Bp[k], [2.5, 97.5]))
        for m in ("opus", "sonnet"):
            for o in ("B", "C"):
                a, c = f"{m}_A", f"{m}_{o}"
                if a in P and c in P:
                    d = np.array(B[a]) - np.array(B[c]); dp = np.array(Bp[a]) - np.array(Bp[c])
                    R[f"{a}-{c}"] = {"strat": [R[a]["strat_auc"] - R[c]["strat_auc"], *np.nanpercentile(d, [2.5, 97.5])],
                                     "pooled": [R[a]["pooled_auc"] - R[c]["pooled_auc"], *np.nanpercentile(dp, [2.5, 97.5])]}
        out[label] = R
    n = out["new_T2_T6"]
    out["K1"] = bool(n.get("opus_A-opus_B", {}).get("strat", [0, 0])[1] > 0)
    out["K2"] = bool(n.get("opus_A-opus_C", {}).get("strat", [0, 0])[1] > 0)
    out["K3"] = bool(n.get("sonnet_A-sonnet_B", {}).get("strat", [0, 0])[1] > 0)
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
