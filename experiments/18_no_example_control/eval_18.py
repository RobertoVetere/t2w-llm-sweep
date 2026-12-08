"""Experiment 18: evaluation (see PROTOCOL.md). Same machinery as experiments 11 and 16; target class ball, deployed network v1.
Env: T2W_QUICK=1 (existing sandboxes only, T1 only), T2W_TARGETS=T1_cwru_test2,... , T2W_RUNS16=sandbox folder."""
import os, sys, json, gc, itertools, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "16_unannounced"), os.path.join(HERE, "..", "11_generality"), os.path.join(HERE, "..", "06_automated_loop"),
                os.path.join(HERE, "..", "08_new_machines"), os.path.join(HERE, "..", "09_alarm_calibration"),
                os.path.join(HERE, "..", "10_one_case")]
import harness18 as H16                                               # noqa: E402
import eval_11 as E11                                                 # noqa: E402  (rivals: anchored gradient, kurtosis)
from eval_11 import E, E8, E9, T6, dataset                            # noqa: E402
QUICK = os.environ.get("T2W_QUICK") == "1"
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
E.BATCH = 32
RUNS = os.environ.get("T2W_RUNS18", os.path.join(HERE, "runs"))
SEEDS = {c: list(s) for c, s in H16.SEEDS.items()}
GRID, DEFAULT = E11.GRID, E11.DEFAULT
LOADERS = {"T1_cwru_test2": T6["T1_cwru_test2"], "T2_haust": T6["T2_haust"], "T3_aalen_6314": T6["T3_aalen_6314"],
           "T4_wust_roller": T6["T4_wust_roller"], "T5_sutstel": E8.sutstel, "T6_mcc5_motor": E8.mcc5}
if os.environ.get("T2W_TARGETS"):
    LOADERS = {k: v for k, v in LOADERS.items() if k in os.environ["T2W_TARGETS"].split(",")}
if QUICK:
    LOADERS = {"T1_cwru_test2": LOADERS["T1_cwru_test2"]}
IR = H16.IR


def set_geom(g):
    E.PV.set_geometry(*g)
    H16.silent_v0.NB, H16.silent_v0.DBALL, H16.silent_v0.DPITCH = g


def main():
    Xc, yc, rc, _, _ = dataset(); M = {}
    for cond, seeds in SEEDS.items():
        for s in seeds:
            p = H16.final_net_path(cond, s, RUNS)
            if QUICK and not p:
                continue
            g = {"llm": p}
            if cond == "C1":                                           # rivals only where there is a fault example
                tr = H16.case_idx(cond, s)
                Zc = E.spectra(Xc[tr]).astype(np.float32).reshape(len(tr), -1)
                _, L0c = E.H.run(H16.silent_v0.HandNet, Xc[tr], rc[tr])
                g.update(Zb=Zc[yc[tr] == IR], Zh=Zc[yc[tr] == 0], cnn=[],
                         anch={cfg: E11.anchored(Zc, L0c.astype(np.float32), yc[tr], *cfg) for cfg in GRID})
                for sd in range(1 if QUICK else 5):
                    np.random.seed(sd); g["cnn"].append(E.PV.train_cnn(Xc, yc, tr, sd))
            M[(cond, s)] = g
        print("models", cond, flush=True)
    del Xc
    out = {"grid": [list(x) for x in GRID], "default": list(DEFAULT), "targets": {}}
    for tname, loader in LOADERS.items():
        T = loader(); geom = T["geom"] or E.CWRU_GEOM; set_geom(geom)
        X, y, rpm, cond_, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        has_base = bool(base.any()); te = ~base
        scale = np.ones(len(y), np.float32)
        if has_base:
            for cc in np.unique(cond_):
                scale[cond_ == cc] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond_ == cc) & base])))
        Z = E.spectra(X).astype(np.float32); Zf = Z.reshape(len(Z), -1); kex = E11.kurt_excess(X)
        full = E9.net_logits(E.handnet.HandNet, X, rpm, f"{tname}/v1_full")
        L0 = E9.net_logits(H16.silent_v0.HandNet, X, rpm, f"{tname}/v0_silent")
        R = {"n_test": int(te.sum()), "per_class_n": np.bincount(y[te], minlength=4).tolist(), "conds": {}}
        cals = (False, True) if has_base else (False,)

        def score(Ls):
            res = {}
            for cal in cals:
                ms = [E.metrics(y[te], E9.decide(L, cond_, base, cal)[te]) for L in Ls]
                res["calibrated" if cal else "raw"] = {"acc": float(np.mean([m["balanced_acc"] for m in ms])),
                    "fa": None if ms[0]["false_alarm_rate"] is None else float(np.mean([m["false_alarm_rate"] for m in ms])),
                    "per_class": {k: float(np.mean([m["per_class"][k] for m in ms])) for k in ms[0]["per_class"]}}
            return res
        ref = {"v0_deployed": score([L0])}
        for (cnd, s), g in M.items():
            D = dict(ref)
            if g["llm"]:
                D["llm_opus"] = score([E9.net_logits(H16.load_net(g["llm"]), X * scale[:, None], rpm, f"{tname}/{cnd}_s{s}")])
            if "anch" in g:
                with torch.no_grad():
                    for cfg, lin in g["anch"].items():
                        D["anch_" + "_".join(str(v) for v in cfg)] = score([L0 + lin(torch.tensor(Zf)).numpy()])
                cos = lambda a, b: (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)
                d = cos(Zf, g["Zb"].mean(0)) - cos(Zf, g["Zh"].mean(0)); Lp = L0.copy()
                Lp[:, IR] = np.maximum(Lp[:, IR], Lp[:, 0] + 10.0 * d); D["prototype"] = score([Lp])
                Lk = L0.copy(); Lk[:, IR] = np.maximum(Lk[:, IR], Lk[:, 0] + (kex - 1.0)); D["kurtosis_rule"] = score([Lk])
                Ls = []
                for net, mu, sd in g["cnn"]:
                    with torch.no_grad():
                        Ls.append(np.concatenate([net((torch.tensor(X[i:i + 256][:, None] * scale[i:i + 256, None, None]) - mu) / sd).numpy()
                                                  for i in range(0, len(X), 256)]))
                D["cnn"] = score(Ls)
            R["conds"].setdefault(cnd, {})[str(s)] = D
        out["targets"][tname] = R; out["failures"] = E9.FAILS
        key = "calibrated" if has_base else "raw"
        summ = {c: {m: round(100 * np.mean([R["conds"][c][s][m][key]["acc"] for s in R["conds"][c] if m in R["conds"][c][s]]), 1)
                    for m in ["v0_deployed", "llm_opus", "anch_" + "_".join(str(v) for v in DEFAULT), "prototype", "kurtosis_rule", "cnn"]
                    if any(m in R["conds"][c][s] for s in R["conds"][c])} for c in R["conds"]}
        print(tname, json.dumps(summ), flush=True)
        name = "results_quick.json" if QUICK else ("results_" + os.environ["T2W_TARGETS"].replace(",", "_") + ".json" if os.environ.get("T2W_TARGETS") else "results.json")
        json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
        del X, Z, Zf; gc.collect()
    set_geom(E.CWRU_GEOM)


if __name__ == "__main__":
    main()
