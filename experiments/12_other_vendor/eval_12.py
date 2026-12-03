"""Exp. 12: evalúa las redes de Qwen exactamente como el exp. 11 (mismos cargadores, misma regla de alarma) y las añade
a los resultados publicados del exp. 11, cuyos rivales recibieron los mismos casos.

  T2W_TARGETS=T1_cwru_test2,T2_haust,... python3 eval_12.py   -> results_<targets>.json en esta carpeta
  python3 analyze_12.py                                         -> H1-H4 para Qwen (analysis.json)
Primera etapa: averías de pista (IR, OR). Las de bola quedan para la segunda etapa (PROTOCOL.md).
"""
import os, sys, json, glob, gc, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "11_generality")]
import harness12                                                      # noqa: E402  (RUNS de Qwen)
import eval_11 as E11                                                 # noqa: E402
H11, E, E9 = E11.H11, E11.E, E11.E9
TASKS = {"IR": [111, 112, 113, 114, 115], "OR": [131, 132, 133, 134, 135]}
NET_ROOT = os.environ.get("T2W_QWEN_RUNS", os.path.join(HERE, "runs"))


def main():
    prev = {}
    for f in glob.glob(os.path.join(HERE, "..", "11_generality", "results_T*.json")):
        d = json.load(open(f)); prev.update(d["targets"]); grid, default = d["grid"], d["default"]
    out = {"grid": grid, "default": default, "targets": {}, "source_rivals": "../11_generality/results_T*.json"}
    for tname, loader in E11.LOADERS.items():
        T = loader(); geom = T["geom"] or E.CWRU_GEOM; E11.set_geom(geom)
        X, y, rpm, cond, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        te = ~base; has_base = bool(base.any())
        scale = np.ones(len(y), np.float32)
        if has_base:
            for cc in np.unique(cond):
                scale[cond == cc] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond == cc) & base])))
        R = json.loads(json.dumps(prev[tname]))
        for task, seeds in TASKS.items():
            for s in seeds:
                p = H11.final_net_path(task, "qwen", s, NET_ROOT)
                L = E9.net_logits(H11.load_net(p, task), X * scale[:, None], rpm, f"{tname}/{task}_qwen_s{s}")
                res = {}
                for cal in ((False, True) if has_base else (False,)):
                    m = E.metrics(y[te], E9.decide(L, cond, base, cal)[te])
                    res["calibrated" if cal else "raw"] = {"acc": float(m["balanced_acc"]), "fa": m["false_alarm_rate"],
                                                           "per_class": {k: float(v) for k, v in m["per_class"].items()}}
                R["tasks"][task][str(s)]["llm_qwen"] = res
                R["tasks"][task][str(s)]["llm_qwen_net"] = os.path.relpath(p, NET_ROOT)
        out["targets"][tname] = R
        key = "calibrated" if has_base else "raw"
        print(tname, {t: round(100 * np.mean([R["tasks"][t][str(s)]["llm_qwen"][key]["acc"] for s in TASKS[t]]), 1) for t in TASKS}, flush=True)
        name = "results_" + "_".join(out["targets"]) + ".json"
        json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
        del X; gc.collect()
    E11.set_geom(E.CWRU_GEOM)


if __name__ == "__main__":
    main()
