"""Exp. 11: evaluación (ver PROTOCOL.md).
Variables: T2W_QUICK=1 (solo sandboxes existentes y T1), T2W_TARGETS=T1_cwru_test2,... , T2W_RUNS=carpeta de sandboxes."""
import os, sys, json, gc, itertools, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop"), os.path.join(HERE, "..", "08_new_machines"),
                os.path.join(HERE, "..", "09_alarm_calibration"), os.path.join(HERE, "..", "10_one_case")]
import harness11 as H11                                               # noqa: E402
import eval_06 as E                                                   # noqa: E402
import eval_08 as E8                                                  # noqa: E402
import eval_09 as E9                                                  # noqa: E402
import harness10 as H10                                               # noqa: E402
from targets import TARGETS as T6                                    # noqa: E402
from common import dataset                                            # noqa: E402
QUICK = os.environ.get("T2W_QUICK") == "1"
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
E.BATCH = 32
RUNS = os.environ.get("T2W_RUNS", os.path.join(HERE, "runs"))
SEEDS = {"IR": [111, 112, 113, 114, 115], "OR": [131, 132, 133, 134, 135], "B": [101, 102, 103, 104, 105]}
LLMS = ["opus", "sonnet"]
GRID = list(itertools.product([1e-3, 1e-2, 1e-1], [100, 300, 1000], [0.0, 1e-2]))   # lr, pasos, weight decay
DEFAULT = (1e-2, 300, 1e-2)
LOADERS = {"T1_cwru_test2": T6["T1_cwru_test2"], "T2_haust": T6["T2_haust"], "T3_aalen_6314": T6["T3_aalen_6314"],
           "T4_wust_roller": T6["T4_wust_roller"], "T5_sutstel": E8.sutstel, "T6_mcc5_motor": E8.mcc5}
if os.environ.get("T2W_TARGETS"):
    LOADERS = {k: v for k, v in LOADERS.items() if k in os.environ["T2W_TARGETS"].split(",")}
if QUICK:
    LOADERS = {"T1_cwru_test2": LOADERS["T1_cwru_test2"]}


def llm_net(task, llm, seed):
    if task == "B" and llm == "opus":                                 # las del exp. 10 (mismos casos: semillas 101-105)
        return H10.final_net_path(1, seed)
    return H11.final_net_path(task, llm, seed, RUNS)


def set_geom(g):
    E.PV.set_geometry(*g)
    for m in (H11.blind_IR, H11.blind_OR):
        m.NB, m.DBALL, m.DPITCH = g


def kurt_excess(X):
    """Curtosis en exceso de cada banda del banco de filtros de v1; se devuelve el máximo sobre bandas."""
    # El banco de filtros no depende de la geometría: se construye con la de CWRU (con 13 rodillos, HandNet(1750) falla)
    g0 = (E.handnet.NB, E.handnet.DBALL, E.handnet.DPITCH); E.PV.set_geometry(*E.CWRU_GEOM)
    fb = E.handnet.HandNet(1750).fb; out = []
    E.PV.set_geometry(*g0)
    with torch.no_grad():
        for i in range(0, len(X), 64):
            y = fb(torch.tensor(X[i:i + 64][:, None]))[:, 0::2]
            m2 = (y ** 2).mean(-1); m4 = (y ** 4).mean(-1)
            out.append((m4 / (m2 ** 2 + 1e-30) - 3.0).max(1).values.numpy())
    return np.concatenate(out)


def anchored(Zc, L0c, yc, lr, steps, wd):
    """Gradiente anclado a la red desplegada: logits = L0 + W·z, W empieza en 0 (no rompe nada mientras no aprenda)."""
    torch.manual_seed(0); lin = nn.Linear(Zc.shape[1], 4); nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    z, l0, t = torch.tensor(Zc), torch.tensor(L0c, dtype=torch.float32), torch.tensor(yc)
    for _ in range(steps):
        opt.zero_grad(); nn.functional.cross_entropy(l0 + lin(z), t).backward(); opt.step()
    return lin


def main():
    Xc, yc, rc, _, _ = dataset(); M = {}
    for task, seeds in SEEDS.items():
        c = H11.CLS[task]; dep = H11.MOD[task].HandNet
        for s in seeds:
            tr = H11.case_idx(task, s)
            Zc = E.spectra(Xc[tr]).astype(np.float32).reshape(len(tr), -1)
            _, L0c = E.H.run(dep, Xc[tr], rc[tr])
            g = {"Zb": Zc[yc[tr] == c], "Zh": Zc[yc[tr] == 0], "llm": {l: llm_net(task, l, s) for l in LLMS},
                 "anch": {cfg: anchored(Zc, L0c.astype(np.float32), yc[tr], *cfg) for cfg in GRID}, "cnn": [], "hand_ft": []}
            for sd in range(1 if QUICK else 5):
                np.random.seed(sd); g["cnn"].append(E.PV.train_cnn(Xc, yc, tr, sd))
                if task == "B":
                    np.random.seed(sd); g["hand_ft"].append(E.PV.train_head(E.spectra(Xc[tr]).astype(np.float32), yc[tr], rc[tr], np.arange(len(tr)), True, sd))
            if QUICK and not any(g["llm"].values()):
                continue
            M[(task, s)] = g
        print("modelos", task, flush=True)
    del Xc
    out = {"grid": [list(x) for x in GRID], "default": list(DEFAULT), "targets": {}}
    for tname, loader in LOADERS.items():
        T = loader(); geom = T["geom"] or E.CWRU_GEOM; set_geom(geom)
        X, y, rpm, cond, base = T["X"], T["y"], T["rpm"], T["cond"], T["base"]; del T["X"]
        has_base = bool(base.any()); te = ~base
        scale = np.ones(len(y), np.float32)
        if has_base:
            for cc in np.unique(cond):
                scale[cond == cc] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond == cc) & base])))
        Z = E.spectra(X).astype(np.float32); Zf = Z.reshape(len(Z), -1); kex = kurt_excess(X)
        full = E9.net_logits(E.handnet.HandNet, X, rpm, f"{tname}/v1_full")
        dep = {task: (full if task == "B" else E9.net_logits(H11.MOD[task].HandNet, X, rpm, f"{tname}/v1_blind_{task}")) for task in SEEDS}
        R = {"n_test": int(te.sum()), "per_class_n": np.bincount(y[te], minlength=4).tolist(), "tasks": {}}
        cals = (False, True) if has_base else (False,)
        def score(Ls):
            res = {}
            for cal in cals:
                ms = [E.metrics(y[te], E9.decide(L, cond, base, cal)[te]) for L in Ls]
                res["calibrated" if cal else "raw"] = {"acc": float(np.mean([m["balanced_acc"] for m in ms])),
                    "fa": None if ms[0]["false_alarm_rate"] is None else float(np.mean([m["false_alarm_rate"] for m in ms])),
                    "per_class": {k: float(np.mean([m["per_class"][k] for m in ms])) for k in ms[0]["per_class"]}}
            return res
        for (task, s), g in M.items():
            c = H11.CLS[task]; L0 = dep[task]; D = {}
            D["v1_deployed"] = score([L0]); D["v1_full"] = score([full])
            for l, p in g["llm"].items():
                if p:
                    Xs = X * scale[:, None]
                    D[f"llm_{l}"] = score([E9.net_logits(H11.load_net(p, task) if not (task == "B" and l == "opus") else E.H.load_net(p), Xs, rpm, f"{tname}/{task}_{l}_s{s}")])
                    del Xs
            with torch.no_grad():
                for cfg, lin in g["anch"].items():
                    D["anch_" + "_".join(str(v) for v in cfg)] = score([L0 + lin(torch.tensor(Zf)).numpy()])
            f = Zf; cos = lambda a, b: (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)
            d = cos(f, g["Zb"].mean(0)) - cos(f, g["Zh"].mean(0)); Lp = L0.copy(); Lp[:, c] = np.maximum(Lp[:, c], Lp[:, 0] + 10.0 * d)
            D["prototype"] = score([Lp])
            Lk = L0.copy(); Lk[:, c] = np.maximum(Lk[:, c], Lk[:, 0] + (kex - 1.0)); D["kurtosis_rule"] = score([Lk])
            Ls = []
            for net, mu, sd in g["cnn"]:
                with torch.no_grad():
                    Ls.append(np.concatenate([net((torch.tensor(X[i:i + 256][:, None] * scale[i:i + 256, None, None]) - mu) / sd).numpy() for i in range(0, len(X), 256)]))
            D["cnn"] = score(Ls)
            if g["hand_ft"]:
                Ls = []
                for h in g["hand_ft"]:
                    h.G = {int(r): E.PV.gather_fixed(int(r), h.S) for r in np.unique(rpm)}; Lh = np.zeros((len(y), 4))
                    with torch.no_grad():
                        for r in np.unique(rpm):
                            mm = rpm == r; Lh[mm] = h(torch.tensor(Z[mm]), int(r)).numpy()
                    Ls.append(Lh)
                D["hand_ft"] = score(Ls)
            R["tasks"].setdefault(task, {})[str(s)] = D
        out["targets"][tname] = R; out["failures"] = E9.FAILS
        key = "calibrated" if has_base else "raw"
        summ = {task: {m: round(100 * np.mean([R["tasks"][task][s][m][key]["acc"] for s in R["tasks"][task] if m in R["tasks"][task][s]]), 1)
                       for m in ["v1_deployed", "llm_opus", "llm_sonnet", "anch_" + "_".join(str(v) for v in DEFAULT), "prototype", "kurtosis_rule", "cnn"]
                       if any(m in R["tasks"][task][s] for s in R["tasks"][task])} for task in R["tasks"]}
        print(tname, json.dumps(summ), flush=True)
        name = "results_quick.json" if QUICK else ("results_" + os.environ["T2W_TARGETS"].replace(",", "_") + ".json" if os.environ.get("T2W_TARGETS") else "results.json")
        json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
        del X, Z, Zf; gc.collect()
    set_geom(E.CWRU_GEOM)


if __name__ == "__main__":
    main()
