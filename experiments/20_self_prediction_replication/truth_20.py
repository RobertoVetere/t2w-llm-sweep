"""Experiment 20: ground truth (same outcomes as experiment 19). Writes truth.json; prints only the number of cells."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "19_self_predicted_failures"), os.path.join(HERE, "..", "11_generality"),
                os.path.join(HERE, "..", "06_automated_loop"), os.path.join(HERE, "..", "08_new_machines"),
                os.path.join(HERE, "..", "09_alarm_calibration"), os.path.join(HERE, "..", "10_one_case")]
import eval_11 as V11                                                 # noqa: E402
from eval_11 import E, E8, E9, T6, H11                                # noqa: E402
from truth_19 import outcomes                                         # noqa: E402
import networks_20 as N                                               # noqa: E402
LOADERS = {"T1_cwru_test2": T6["T1_cwru_test2"], "T2_haust": T6["T2_haust"], "T3_aalen_6314": T6["T3_aalen_6314"],
           "T4_wust_roller": T6["T4_wust_roller"], "T5_sutstel": E8.sutstel, "T6_mcc5_motor": E8.mcc5}


def main():
    nets = N.networks(); out = {}
    for tname, loader in LOADERS.items():
        T = loader(); V11.set_geom(T["geom"] or E.CWRU_GEOM)
        X, y, rpm, cond_, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        cal = bool(base.any()); te = ~base
        scale = np.ones(len(y), np.float32)
        if cal:
            for cc in np.unique(cond_):
                scale[cond_ == cc] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond_ == cc) & base])))
        for nid, (task, llm, path) in nets.items():
            L = E9.net_logits(H11.load_net(path, task), X * scale[:, None], rpm, f"{tname}/{nid}")
            out.setdefault(nid, {})[tname] = outcomes(y[te], E9.decide(L, cond_, base, cal)[te])
        del X
    V11.set_geom(E.CWRU_GEOM)
    json.dump(out, open(os.path.join(HERE, "truth.json"), "w"), indent=1)
    print("cells:", sum(len(o) for m in out.values() for o in m.values()))


if __name__ == "__main__":
    main()
