"""Exp. 11: contraste de las hipótesis H1-H4 de PROTOCOL.md a partir de los resultados guardados.

  python analyze_11.py            -> imprime las tablas y escribe analysis.json
IC 95 %: remuestreo de sorteos (10 000 réplicas, pareado: mismos casos para el LLM y el rival).
"""
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
NEWC = {"IR": "IR", "OR": "OR", "B": "B"}
CLASSES = ["Normal", "IR", "B", "OR"]
NEW_MACHINES = ["T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
RIVALS = ["anch_default", "kurtosis_rule", "prototype", "cnn"]
LLMS = ["llm_opus", "llm_sonnet"]
RNG = np.random.default_rng(0)


def load():
    R = {"targets": {}}
    for f in sorted(glob.glob(os.path.join(HERE, "results_T*.json"))):
        d = json.load(open(f)); R["targets"].update(d["targets"]); R["default"] = d["default"]; R["grid"] = d["grid"]
    return R


def ci(diffs, n=10000):
    d = np.asarray(diffs, float)
    boots = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    R = load(); T = R["targets"]; dkey = "anch_" + "_".join(str(v) for v in R["default"])
    gkeys = ["anch_" + "_".join(str(v) for v in g) for g in R["grid"]]
    have_new = [t for t in NEW_MACHINES if t in T]
    out = {}
    for task in ("IR", "OR", "B"):
        seeds = sorted(T["T1_cwru_test2"]["tasks"][task])
        c = NEWC[task]; others = [k for k in CLASSES if k != c]
        def acc(t, s, m, key):
            D = T[t]["tasks"][task][s]
            m = dkey if m == "anch_default" else m
            return D[m][key]["acc"] if m in D else None
        def pc(t, s, m, k):
            return T[t]["tasks"][task][s][m]["raw"]["per_class"].get(k)
        def newmean(s, m):
            v = [acc(t, s, m, "calibrated") for t in have_new]
            return None if any(x is None for x in v) else float(np.mean(v))
        # mejor configuración del gradiente anclado elegida mirando la prueba (ventaja máxima para el rival)
        best_t1 = max(gkeys, key=lambda g: np.mean([acc("T1_cwru_test2", s, g, "raw") for s in seeds]))
        best_new = max(gkeys, key=lambda g: np.mean([newmean(s, g) for s in seeds])) if have_new else None
        for llm in LLMS:
            if any(llm not in T["T1_cwru_test2"]["tasks"][task][s] for s in seeds):
                continue
            r = {"seeds": seeds}
            # H1 y H2 en T1
            gain = [pc("T1_cwru_test2", s, llm, c) - pc("T1_cwru_test2", s, "v1_deployed", c) for s in seeds]
            r["H1_new_class_gain"] = ci(gain); r["H1"] = bool(np.mean(gain) >= 0.20)
            drop = [np.mean([pc("T1_cwru_test2", s, "v1_deployed", k) for k in others]) - np.mean([pc("T1_cwru_test2", s, llm, k) for k in others]) for s in seeds]
            r["H2_other_classes_drop"] = ci(drop); r["H2"] = bool(np.mean(drop) <= 0.05)
            r["T1_acc"] = {m: float(np.mean([acc("T1_cwru_test2", s, m, "raw") for s in seeds])) for m in ["v1_deployed", llm] + RIVALS}
            r["T1_acc"]["anch_best_by_test"] = float(np.mean([acc("T1_cwru_test2", s, best_t1, "raw") for s in seeds]))
            r["T1_per_class_llm"] = {k: float(np.mean([pc("T1_cwru_test2", s, llm, k) for s in seeds])) for k in CLASSES}
            r["H3"] = {}
            for rv in RIVALS + ["anch_best_by_test"]:
                rvk = best_t1 if rv == "anch_best_by_test" else rv
                d = [acc("T1_cwru_test2", s, llm, "raw") - acc("T1_cwru_test2", s, rvk, "raw") for s in seeds]
                r["H3"][rv] = {"diff_ci": ci(d), "wins": int(sum(x > 0 for x in d)), "pass": bool(ci(d)[1] > 0)}
            if have_new:
                r["new_machines"] = have_new
                r["new_acc"] = {m: float(np.mean([newmean(s, m) for s in seeds])) for m in ["v1_deployed", llm] + RIVALS}
                r["new_acc"]["anch_best_by_test"] = float(np.mean([newmean(s, best_new) for s in seeds]))
                r["new_per_machine"] = {t: {m: float(np.mean([acc(t, s, m, "calibrated") for s in seeds])) for m in ["v1_deployed", llm] + RIVALS} for t in have_new}
                r["H4"] = {}
                for rv in RIVALS + ["anch_best_by_test"]:
                    rvk = best_new if rv == "anch_best_by_test" else rv
                    d = [newmean(s, llm) - newmean(s, rvk) for s in seeds]
                    r["H4"][rv] = {"diff_ci": ci(d), "wins": int(sum(x > 0 for x in d)), "pass": bool(ci(d)[1] > 0)}
            r["anch_best_cfg"] = {"T1": best_t1, "new": best_new}
            out[f"{task}_{llm[4:]}"] = r
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1)
    p = lambda x: f"{100 * x:.1f}"
    for k, r in out.items():
        print(f"\n== {k}  (sorteos {r['seeds']})")
        g = r["H1_new_class_gain"]; d = r["H2_other_classes_drop"]
        print(f"  H1 ganancia en la clase nueva (T1): {p(g[0])} [{p(g[1])}, {p(g[2])}] -> {'SÍ' if r['H1'] else 'NO'}")
        print(f"  H2 caída en las otras clases (T1): {p(d[0])} [{p(d[1])}, {p(d[2])}] -> {'SÍ' if r['H2'] else 'NO'}")
        print("  T1 exactitud:", {m: p(v) for m, v in r["T1_acc"].items()})
        for rv, h in r["H3"].items():
            print(f"  H3 vs {rv:18s} dif {p(h['diff_ci'][0])} [{p(h['diff_ci'][1])}, {p(h['diff_ci'][2])}] gana {h['wins']}/5 -> {'SÍ' if h['pass'] else 'NO'}")
        if "H4" in r:
            print("  Nuevas (" + ",".join(m[:2] for m in r["new_machines"]) + "):", {m: p(v) for m, v in r["new_acc"].items()})
            for rv, h in r["H4"].items():
                print(f"  H4 vs {rv:18s} dif {p(h['diff_ci'][0])} [{p(h['diff_ci'][1])}, {p(h['diff_ci'][2])}] gana {h['wins']}/5 -> {'SÍ' if h['pass'] else 'NO'}")


if __name__ == "__main__":
    main()
