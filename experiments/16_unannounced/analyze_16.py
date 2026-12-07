"""Experiment 16: tests of hypotheses H1-H5 in PROTOCOL.md from the saved results.
  python analyze_16.py   -> prints the tables and writes analysis.json
95 % CI: bootstrap over draws (10 000 replicates); paired between the LLM and a rival (same cases), unpaired C1 vs C0."""
import os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["Normal", "IR", "B", "OR"]
NEW = ["T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
RIVALS = ["anch_default", "kurtosis_rule", "prototype", "cnn"]
REFS = ["v0_deployed", "v1_full"]
RNG = np.random.default_rng(0)
T1 = "T1_cwru_test2"


def load():
    R = {"targets": {}}
    for f in sorted(glob.glob(os.path.join(HERE, "results_T*.json"))) or [os.path.join(HERE, "results.json")]:
        d = json.load(open(f)); R["targets"].update(d["targets"]); R["default"] = d["default"]; R["grid"] = d["grid"]
    return R


def ci(d, n=10000):
    d = np.asarray(d, float); b = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ci2(a, b, n=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    bs = a[RNG.integers(0, len(a), (n, len(a)))].mean(1) - b[RNG.integers(0, len(b), (n, len(b)))].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    R = load(); T = R["targets"]; dkey = "anch_" + "_".join(str(v) for v in R["default"])
    gkeys = ["anch_" + "_".join(str(v) for v in g) for g in R["grid"]]; new = [t for t in NEW if t in T]
    key = lambda m: dkey if m == "anch_default" else m
    acc = lambda t, c, s, m, k: T[t]["conds"][c][s][key(m)][k]["acc"]
    pc = lambda c, s, m, k: T[T1]["conds"][c][s][m]["raw"]["per_class"][k]
    nm = lambda c, s, m: float(np.mean([acc(t, c, s, m, "calibrated") for t in new]))
    out = {}
    c1 = sorted(s for s in T[T1]["conds"]["C1"] if "llm_opus" in T[T1]["conds"]["C1"][s])
    c0 = sorted(s for s in T[T1]["conds"].get("C0", {}) if "llm_opus" in T[T1]["conds"]["C0"][s])
    gain = [pc("C1", s, "llm_opus", "IR") - pc("C1", s, "v0_deployed", "IR") for s in c1]
    out["H1_IR_gain"] = ci(gain); out["H1"] = bool(np.mean(gain) >= 0.20)
    drop = [np.mean([pc("C1", s, "v0_deployed", k) - pc("C1", s, "llm_opus", k) for k in ("Normal", "B")]) for s in c1]
    out["H2_Normal_B_drop"] = ci(drop); out["H2"] = bool(np.mean(drop) <= 0.05)
    if c0:
        d = ci2([pc("C1", s, "llm_opus", "IR") for s in c1], [pc("C0", s, "llm_opus", "IR") for s in c0])
        out["H3_IR_C1_minus_C0"] = d; out["H3"] = bool(d[1] > 0)
    out["T1_per_class"] = {c: {m: {k: float(np.mean([pc(c, s, m, k) for s in ss])) for k in CLASSES} for m in REFS + ["llm_opus"]}
                           for c, ss in (("C1", c1), ("C0", c0)) if ss}
    best1 = max(gkeys, key=lambda g: np.mean([acc(T1, "C1", s, g, "raw") for s in c1]))
    out["T1_acc"] = {m: float(np.mean([acc(T1, "C1", s, m, "raw") for s in c1])) for m in REFS + ["llm_opus"] + RIVALS}
    out["T1_acc"]["anch_best_by_test"] = float(np.mean([acc(T1, "C1", s, best1, "raw") for s in c1]))
    if c0:
        out["T1_acc_C0_llm"] = float(np.mean([acc(T1, "C0", s, "llm_opus", "raw") for s in c0]))
    out["H4"] = {}
    for rv in RIVALS + ["anch_best_by_test", "v1_full"]:
        d = [acc(T1, "C1", s, "llm_opus", "raw") - acc(T1, "C1", s, best1 if rv == "anch_best_by_test" else rv, "raw") for s in c1]
        out["H4"][rv] = {"diff_ci": ci(d), "wins": int(sum(x > 0 for x in d)), "pass": bool(ci(d)[1] > 0)}
    if new:
        bestn = max(gkeys, key=lambda g: np.mean([nm("C1", s, g) for s in c1]))
        out["new_acc"] = {m: float(np.mean([nm("C1", s, m) for s in c1])) for m in REFS + ["llm_opus"] + RIVALS}
        out["new_acc"]["anch_best_by_test"] = float(np.mean([nm("C1", s, bestn) for s in c1]))
        if c0:
            out["new_acc_C0_llm"] = float(np.mean([nm("C0", s, "llm_opus") for s in c0]))
        out["H5"] = {}
        for rv in RIVALS + ["anch_best_by_test", "v1_full"]:
            d = [nm("C1", s, "llm_opus") - nm("C1", s, bestn if rv == "anch_best_by_test" else rv) for s in c1]
            out["H5"][rv] = {"diff_ci": ci(d), "wins": int(sum(x > 0 for x in d)), "pass": bool(ci(d)[1] > 0)}
    out["seeds"] = {"C1": c1, "C0": c0}
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
