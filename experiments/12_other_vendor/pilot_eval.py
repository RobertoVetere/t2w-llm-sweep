"""Exp. 12, piloto: la red de un sandbox en T1 (prueba limpia de CWRU, sin calibrar), como en el exp. 11.
  python pilot_eval.py TASK SEED"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "11_generality"), os.path.join(HERE, "..", "06_automated_loop")]
import harness12  # noqa: F401  (fija RUNS=/tmp/wsp12)
import harness11 as H11, eval_11 as E11                               # noqa: E402
task, seed = sys.argv[1], int(sys.argv[2])
T = E11.LOADERS_ALL["T1_cwru_test2"]() if hasattr(E11, "LOADERS_ALL") else E11.T6["T1_cwru_test2"]()
E11.set_geom(T["geom"] or E11.E.CWRU_GEOM)
X, y, rpm = T["X"], T["y"], T["rpm"]
out = {}
for name, path in [("qwen", harness12.final_net_path(task, seed))]:
    L = E11.E9.net_logits(H11.load_net(path, task), X, rpm, f"T1/{task}_{name}_s{seed}")
    m = E11.E.metrics(y, L.argmax(1)); out[name] = m
    print(name, round(100 * m["balanced_acc"], 1), {k: round(100 * v) for k, v in m["per_class"].items()})
ref = json.load(open(os.path.join(HERE, "..", "11_generality", "results_T1_cwru_test2_T2_haust_T3_aalen_6314.json")))["targets"]["T1_cwru_test2"]["tasks"][task][str(seed)]
for k in ["v1_deployed", "llm_opus", "llm_sonnet"]:
    print(k, round(100 * ref[k]["raw"]["acc"], 1), {c: round(100 * v) for c, v in ref[k]["raw"]["per_class"].items()})
