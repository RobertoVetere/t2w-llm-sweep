"""Exp. 09: umbral de alarma calibrado con la línea base sana (ver PROTOCOL.md)."""
import os, sys, json, gc, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "06_automated_loop"), os.path.join(HERE, "..", "08_new_machines")]
import eval_06 as E                                                   # noqa: E402
import eval_08 as E8                                                  # noqa: E402
from targets import TARGETS as T6                                    # noqa: E402
from common import dataset, feedback_idx                              # noqa: E402
QUICK = os.environ.get("T2W_QUICK") == "1"
E8.QUICK = QUICK
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
Q = 95
LOADERS = {"T2_haust": T6["T2_haust"], "T3_aalen_6314": T6["T3_aalen_6314"], "T4_wust_roller": T6["T4_wust_roller"],
           "T5_sutstel": E8.sutstel, "T6_mcc5_motor": E8.mcc5}
if QUICK:
    LOADERS = {"T5_sutstel": E8.sutstel}
DRAWS = [1] if QUICK else E.DRAWS
FAILS = []


def net_logits(make, X, rpm, tag):
    """Salidas de una red escrita; si falla, cuenta como 'sana' (regla del exp. 06)."""
    L = np.zeros((len(X), 4)); L[:, 0] = 1.0; L[:, 1:] = -1.0
    for r in np.unique(rpm):
        m = np.where(rpm == r)[0]
        try:
            make(int(r))
        except Exception as e:                                       # noqa: BLE001
            FAILS.append((tag, int(r), "no se construye: " + repr(e)[:60], int(len(m)))); continue
        for i in range(0, len(m), E.BATCH):
            ii = m[i:i + E.BATCH]; _, lg = E.H.run(make, X[ii], rpm[ii])
            bad = ~np.isfinite(lg).all(1)
            lg[bad] = [1.0, -1.0, -1.0, -1.0]; L[ii] = lg
            if bad.any(): FAILS.append((tag, int(r), "logits no finitos", int(bad.sum())))
    return L


def decide(L, cond, base, calibrated):
    m = L[:, 1:].max(1) - L[:, 0]
    tau = np.zeros(len(L))
    if calibrated:
        for c in np.unique(cond):
            sel = (cond == c) & base
            tau[cond == c] = max(0.0, float(np.percentile(m[sel], Q))) if sel.any() else 0.0
    return np.where(m > tau, 1 + L[:, 1:].argmax(1), 0)


def main():
    Xc, yc, rc, _, _ = dataset(); grad = {}
    for k in DRAWS:
        tr = feedback_idx(k); Zc = E.spectra(Xc[tr]).astype(np.float32); idx = np.arange(len(tr)); g = {"hand_ft": [], "residual_only": [], "cnn": []}
        for s in range(5):
            np.random.seed(s); g["hand_ft"].append(E.PV.train_head(Zc, yc[tr], rc[tr], idx, True, s))
            np.random.seed(s); g["residual_only"].append(E.PV.train_head(Zc, yc[tr], rc[tr], idx, False, s))
            np.random.seed(s); g["cnn"].append(E.PV.train_cnn(Xc, yc, tr, s))
        grad[k] = g; print("gradiente sorteo", k, flush=True)
    del Xc
    loops = {k: E.H.final_net_path(k) for k in DRAWS}
    out = {"q": Q, "targets": {}}
    for tname, loader in LOADERS.items():
        T = loader(); E.PV.set_geometry(*T["geom"])
        X, y, rpm, cond, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        scale = np.ones(len(y), np.float32)
        for c in np.unique(cond):
            scale[cond == c] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond == c) & base])))
        te = ~base
        logits = {"v1": [net_logits(E.handnet.HandNet, X, rpm, f"{tname}/v1")]}
        Z = E.spectra(X).astype(np.float32)
        for k in DRAWS:
            Net = E.H.load_net(loops[k])
            Xs = X * scale[:, None]
            logits.setdefault("loop_baseline", []).append((k, net_logits(Net, Xs, rpm, f"{tname}/draw{k}")))
            for nm in ("hand_ft", "residual_only"):
                for h in grad[k][nm]:
                    h.G = {int(r): E.PV.gather_fixed(int(r), h.S) for r in np.unique(rpm)}; L = np.zeros((len(y), 4))
                    with torch.no_grad():
                        for r in np.unique(rpm):
                            mm = rpm == r; L[mm] = h(torch.tensor(Z[mm]), int(r)).numpy()
                    logits.setdefault(nm, []).append((k, L))
            for tag, XX in (("cnn", X), ("cnn_baseline", Xs)):
                for net, mu, sd in grad[k]["cnn"]:
                    with torch.no_grad():
                        L = np.concatenate([net((torch.tensor(XX[i:i + 256][:, None]) - mu) / sd).numpy() for i in range(0, len(XX), 256)])
                    logits.setdefault(tag, []).append((k, L))
            del Xs; gc.collect()
        R = {"n_test": int(te.sum()), "methods": {}}
        for meth, Ls in logits.items():
            R["methods"][meth] = {}
            for cal in (False, True):
                per = {}
                for item in Ls:
                    k, L = item if isinstance(item, tuple) else (None, item)
                    mt = E.metrics(y[te], decide(L, cond, base, cal)[te])
                    per.setdefault(k, []).append((mt["balanced_acc"], mt["false_alarm_rate"], mt["per_class"]))
                accs = [np.mean([a for a, _, _ in v]) for v in per.values()]
                fas = [np.mean([f for _, f, _ in v]) for v in per.values()]
                R["methods"][meth]["calibrated" if cal else "raw"] = {"acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
                    "fa_mean": float(np.mean(fas)), "per_draw_acc": [float(a) for a in accs],
                    "per_class": {c: float(np.mean([pc[c] for v in per.values() for _, _, pc in v])) for c in per[list(per)[0]][0][2]}}
        out["targets"][tname] = R
        print(tname, {m: (round(100 * v["raw"]["acc_mean"], 1), round(100 * v["raw"]["fa_mean"]), round(100 * v["calibrated"]["acc_mean"], 1),
                          round(100 * v["calibrated"]["fa_mean"])) for m, v in R["methods"].items()}, flush=True)
        out["failures"] = FAILS
        json.dump(out, open(os.path.join(HERE, "results_quick.json" if QUICK else "results.json"), "w"), indent=1)
        del X, Z, logits; gc.collect()
    E.PV.set_geometry(*E.CWRU_GEOM)


if __name__ == "__main__":
    main()
