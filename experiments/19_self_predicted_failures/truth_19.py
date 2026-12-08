"""Experiment 19: ground truth (see PROTOCOL.md). Writes truth.json and prints only how many cells were computed."""
import os, sys, json, numpy as np, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
X16, X18 = os.path.join(HERE, "..", "16_unannounced"), os.path.join(HERE, "..", "18_no_example_control")
sys.path[:0] = [X16, X18, os.path.join(HERE, "..", "11_generality"), os.path.join(HERE, "..", "06_automated_loop"),
                os.path.join(HERE, "..", "08_new_machines"), os.path.join(HERE, "..", "09_alarm_calibration"),
                os.path.join(HERE, "..", "10_one_case")]
import eval_16 as V16                                                 # noqa: E402
from eval_16 import E, E9                                             # noqa: E402
import harness16, harness18                                           # noqa: E402
import networks_19 as N                                               # noqa: E402
CLASSES = ["Normal", "IR", "B", "OR"]


def outcomes(y, p):
    has = lambda c: bool((y == c).any())
    rec = lambda c: float(np.mean(p[y == c] == c))
    o = {}
    for c, name in ((1, "miss_IR"), (2, "miss_B"), (3, "miss_OR")):
        if has(c): o[name] = int(rec(c) < 0.5)
    o["false_alarms"] = int(np.mean(p[y == 0] != 0) > 0.10)
    races = np.isin(y, [1, 3]); o["races_as_ball"] = int(np.mean(p[races] == 2) > 0.20)
    if has(2): o["ball_as_races"] = int(np.mean(np.isin(p[y == 2], [1, 3])) > 0.20)
    return o


def main():
    nets = N.networks(); out = {}
    for tname, loader in V16.LOADERS.items():
        T = loader(); geom = T["geom"] or E.CWRU_GEOM
        V16.set_geom(geom); harness18.silent_v0.NB, harness18.silent_v0.DBALL, harness18.silent_v0.DPITCH = geom
        X, y, rpm, cond_, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        cal = bool(base.any()); te = ~base
        scale = np.ones(len(y), np.float32)
        if cal:
            for cc in np.unique(cond_):
                scale[cond_ == cc] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond_ == cc) & base])))
        for nid, (exp, path) in nets.items():
            H = harness16 if exp == 16 else harness18
            L = E9.net_logits(H.load_net(path), X * scale[:, None], rpm, f"{tname}/{nid}")
            out.setdefault(nid, {})[tname] = outcomes(y[te], E9.decide(L, cond_, base, cal)[te])
        del X
    V16.set_geom(E.CWRU_GEOM)
    json.dump(out, open(os.path.join(HERE, "truth.json"), "w"), indent=1)
    print("cells:", sum(len(o) for m in out.values() for o in m.values()))


if __name__ == "__main__":
    main()
