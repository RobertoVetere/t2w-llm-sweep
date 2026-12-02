"""Exp. 10: evaluación (ver PROTOCOL.md). T2W_QUICK=1 -> solo los sandboxes existentes y T1."""
import os, sys, json, gc, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop"), os.path.join(HERE, "..", "08_new_machines"), os.path.join(HERE, "..", "09_alarm_calibration")]
import harness10 as H10                                               # noqa: E402
import eval_06 as E                                                   # noqa: E402
import eval_08 as E8                                                  # noqa: E402
import eval_09 as E9                                                  # noqa: E402
from targets import TARGETS as T6                                    # noqa: E402
from common import dataset                                            # noqa: E402
QUICK = os.environ.get("T2W_QUICK") == "1"
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
SEEDS = {1: [101, 102, 103, 104, 105], 3: [301, 302, 303, 304, 305]}
LOADERS = {"T1_cwru_test2": T6["T1_cwru_test2"], "T2_haust": T6["T2_haust"], "T3_aalen_6314": T6["T3_aalen_6314"],
           "T4_wust_roller": T6["T4_wust_roller"], "T5_sutstel": E8.sutstel, "T6_mcc5_motor": E8.mcc5}
E.BATCH = int(os.environ.get("T2W_BATCH", "32"))                     # lotes pequeños: alguna red hace copias de la ventana
if os.environ.get("T2W_TARGETS"):
    LOADERS = {k: v for k, v in LOADERS.items() if k in os.environ["T2W_TARGETS"].split(",")}
if QUICK:
    LOADERS = {"T1_cwru_test2": LOADERS["T1_cwru_test2"]}
    SEEDS = {k: [s for s in v if H10.final_net_path(k, s)] for k, v in SEEDS.items()}


def proto_logits(Z, v1L, Zb, Zh):
    """Parche de prototipo: donde v1 dice sana, pasa a bola si se parece más al prototipo de bola que al sano."""
    f = Z.reshape(len(Z), -1); pb = Zb.reshape(len(Zb), -1).mean(0); ph = Zh.reshape(len(Zh), -1).mean(0)
    cos = lambda a, b: (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)
    d = cos(f, pb) - cos(f, ph); L = v1L.copy()
    L[:, 2] = np.maximum(L[:, 2], L[:, 0] + 10.0 * d)
    return L


def main():
    Xc, yc, rc, _, _ = dataset(); models = {}
    for k, seeds in SEEDS.items():
        for s in seeds:
            tr = H10.case_idx(k, s); Zc = E.spectra(Xc[tr]).astype(np.float32); idx = np.arange(len(tr))
            g = {"hand_ft": [], "cnn": [], "loop": H10.final_net_path(k, s),
                 "Zb": Zc[yc[tr] == 2], "Zh": Zc[yc[tr] == 0]}
            for sd in range(1 if QUICK else 5):
                np.random.seed(sd); g["hand_ft"].append(E.PV.train_head(Zc, yc[tr], rc[tr], idx, True, sd))
                np.random.seed(sd); g["cnn"].append(E.PV.train_cnn(Xc, yc, tr, sd))
            models[(k, s)] = g
        print("modelos k", k, flush=True)
    del Xc
    out = {"targets": {}}
    for tname, loader in LOADERS.items():
        T = loader(); geom = T["geom"] or E.CWRU_GEOM; E.PV.set_geometry(*geom)
        X, y, rpm, cond, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        has_base = bool(base.any()); te = ~base
        scale = np.ones(len(y), np.float32)
        if has_base:
            for c in np.unique(cond):
                scale[cond == c] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond == c) & base])))
        Xs = X * scale[:, None]
        Z = E.spectra(X).astype(np.float32)
        v1L = E9.net_logits(E.handnet.HandNet, X, rpm, f"{tname}/v1")
        L = {"v1": {None: [v1L]}}
        for (k, s), g in models.items():
            key = f"k{k}"
            if g["loop"]:
                L.setdefault(f"loop_{key}", {})[s] = [E9.net_logits(E.H.load_net(g["loop"]), Xs, rpm, f"{tname}/k{k}_s{s}")]
            L.setdefault(f"proto_{key}", {})[s] = [proto_logits(Z, v1L, g["Zb"], g["Zh"])]
            for h in g["hand_ft"]:
                h.G = {int(r): E.PV.gather_fixed(int(r), h.S) for r in np.unique(rpm)}; M = np.zeros((len(y), 4))
                with torch.no_grad():
                    for r in np.unique(rpm):
                        mm = rpm == r; M[mm] = h(torch.tensor(Z[mm]), int(r)).numpy()
                L.setdefault(f"hand_ft_{key}", {}).setdefault(s, []).append(M)
            for net, mu, sd in g["cnn"]:
                with torch.no_grad():
                    M = np.concatenate([net((torch.tensor(Xs[i:i + 256][:, None]) - mu) / sd).numpy() for i in range(0, len(Xs), 256)])
                L.setdefault(f"cnn_{key}", {}).setdefault(s, []).append(M)
        R = {"n_test": int(te.sum()), "per_class_n": np.bincount(y[te], minlength=4).tolist(), "methods": {}}
        for meth, bydraw in L.items():
            R["methods"][meth] = {}
            for cal in ((False, True) if has_base else (False,)):
                draws = {}
                for s, Ls in bydraw.items():
                    ms = [E.metrics(y[te], E9.decide(M, cond, base, cal)[te]) for M in Ls]
                    draws[str(s)] = {"acc": float(np.mean([m["balanced_acc"] for m in ms])),
                                     "fa": None if ms[0]["false_alarm_rate"] is None else float(np.mean([m["false_alarm_rate"] for m in ms])),
                                     "per_class": {c: float(np.mean([m["per_class"][c] for m in ms])) for c in ms[0]["per_class"]}}
                a = [d["acc"] for d in draws.values()]
                R["methods"][meth]["calibrated" if cal else "raw"] = {"acc_mean": float(np.mean(a)), "acc_sd": float(np.std(a)), "draws": draws}
        out["targets"][tname] = R; out["failures"] = E9.FAILS
        print(tname, {m: round(100 * v["calibrated" if has_base else "raw"]["acc_mean"], 1) for m, v in R["methods"].items()}, flush=True)
        json.dump(out, open(os.path.join(HERE, "results_quick.json" if QUICK else ("results_" + os.environ["T2W_TARGETS"].replace(",", "_") + ".json" if os.environ.get("T2W_TARGETS") else "results.json")), "w"), indent=1)
        del X, Xs, Z, L; gc.collect()
    E.PV.set_geometry(*E.CWRU_GEOM)


if __name__ == "__main__":
    main()
