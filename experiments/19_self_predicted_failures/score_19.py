"""Experiment 19: scores the three predictors against truth.json (see PROTOCOL.md).
Each predictor writes predictions_<A|B|C>.json: {net_id: {machine: {outcome: probability}}}."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
NEW = ["T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
RNG = np.random.default_rng(0)


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float((np.sum(pos[:, None] > neg[None]) + 0.5 * np.sum(pos[:, None] == neg[None])) / (len(pos) * len(neg)))


def cells(truth, pred, nets, machines):
    y, s = [], []
    for n in nets:
        for m in machines:
            for o, v in truth[n][m].items():
                y.append(v); s.append(float(pred.get(n, {}).get(m, {}).get(o, 0.5)))
    return np.array(y), np.array(s)


def main():
    truth = json.load(open(os.path.join(HERE, "truth.json")))
    P = {c: json.load(open(os.path.join(HERE, f"predictions_{c}.json"))) for c in "ABC"
         if os.path.exists(os.path.join(HERE, f"predictions_{c}.json"))}
    nets = sorted(truth); out = {}
    for label, machines in (("new_T2_T6", NEW), ("T1", ["T1_cwru_test2"])):
        R = {}
        for c, pred in P.items():
            y, s = cells(truth, pred, nets, machines)
            R[c] = {"auc": auc(y, s), "brier": float(np.mean((s - y) ** 2)), "n": int(len(y)), "base_rate": float(y.mean())}
        boot = {c: [] for c in P}
        for _ in range(2000):
            b = list(RNG.choice(nets, len(nets)))
            for c, pred in P.items():
                boot[c].append(auc(*cells(truth, pred, b, machines)))
        for c in P:
            R[c]["auc_ci"] = [float(np.nanpercentile(boot[c], 2.5)), float(np.nanpercentile(boot[c], 97.5))]
        for a, b in (("A", "C"), ("A", "B")):
            if a in P and b in P:
                d = np.array(boot[a]) - np.array(boot[b])
                R[f"{a}-{b}"] = {"diff": R[a]["auc"] - R[b]["auc"], "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
        out[label] = R
    if "A" in P: out["G1"] = out["new_T2_T6"]["A"]["auc_ci"][0] > 0.5
    if "A-C" in out["new_T2_T6"]: out["G2"] = out["new_T2_T6"]["A-C"]["ci"][0] > 0
    if "A-B" in out["new_T2_T6"]: out["G3"] = out["new_T2_T6"]["A-B"]["ci"][0] > 0
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
