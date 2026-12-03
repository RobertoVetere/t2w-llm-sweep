"""Exp. 13, protocolo v3, parte C: evaluación del arreglo con un solo error en el motor WEG (ver PROTOCOL_v3.md).
python eval13C.py -> resultsC.json"""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import harness13 as H, data13 as D                                     # noqa: E402
from eval13A import zrep, CNN, decide, R                               # noqa: E402
RUNS = os.path.join(HERE, "runs"); SEEDS = [401, 402, 403, 404, 405]; LLMS = ["opus", "sonnet"]; NB = 10000
GRID = [(lr, st, wd) for lr in (1e-3, 1e-2, 1e-1) for st in (100, 300, 1000) for wd in (0.0, 1e-2)]; DEFAULT = (1e-2, 300, 1e-2)


def final_path(llm, seed):
    d = os.path.join(RUNS, f"WEG_{llm}_s{seed}")
    for it in (2, 1):
        c = os.path.join(d, f"check_iter{it}.json")
        if os.path.exists(c) and json.load(open(c))["status"] == "accepted":
            return os.path.join(d, f"iter{it}.py"), it
    return None, 0


def sideband_level(X, rated_slip):
    out = np.full(len(X), -np.inf)
    for i, x in enumerate(X[:, 0].astype(np.float64)):
        T = len(x) / D.FS; n = 8 * len(x); F = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)); f = np.fft.rfftfreq(n, 1 / D.FS)
        s = (f > 10) & (f < 80); j = np.where(s)[0][np.argmax(F[s])]; f1 = f[j]; dB = 20 * np.log10(np.maximum(F, 1e-12) / F[j])
        lo, hi = f1 * (1 - 2 * 1.5 * rated_slip), min(f1 * (1 - 2 * 0.25 * rated_slip), f1 - 2 / T)
        k = np.where((f >= lo) & (f <= hi))[0]; k = k[(k > 0) & (k < len(F) - 1)]
        loc = k[(F[k] > F[k - 1]) & (F[k] >= F[k + 1])]
        if len(loc): out[i] = dB[loc].max()
    return out


def rivals(Xc, yc, Lc_v1, X, Lv1, machine):
    """Logits de cada rival sobre X, entrenados/ajustados con los 6 casos."""
    Zc, Z = zrep(Xc), zrep(X); out = {}
    def grad(lr, st, wd):
        torch.manual_seed(0); W = torch.zeros(4, Z.shape[1], requires_grad=True); opt = torch.optim.Adam([W], lr, weight_decay=wd)
        Zt, L0, yt = torch.tensor(Zc), torch.tensor(Lc_v1, dtype=torch.float32), torch.tensor(yc)
        for _ in range(st):
            opt.zero_grad(); torch.nn.functional.cross_entropy(L0 + Zt @ W.T, yt).backward(); opt.step()
        return Lv1 + Z @ W.detach().double().numpy().T
    out["grad_grid"] = {f"{lr}_{st}_{wd}": grad(lr, st, wd) for lr, st, wd in GRID}
    out["grad_default"] = out["grad_grid"][f"{DEFAULT[0]}_{DEFAULT[1]}_{DEFAULT[2]}"]
    lvl = sideband_level(X, machine["rated_slip"]); L = Lv1.copy(); fire = lvl > -45
    L[fire, 1] = np.maximum(L[fire, 1], L[fire][:, [0, 2, 3]].max(1) + (lvl[fire] + 45) / 3); out["textbook"] = L
    cos = lambda a, b: (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)
    dd = cos(Z, Zc[yc == 1].mean(0)) - cos(Z, Zc[yc == 0].mean(0)); L = Lv1.copy(); L[:, 1] = np.maximum(L[:, 1], L[:, 0] + 10 * dd); out["prototype"] = L
    cn = []
    for s in range(5):
        torch.manual_seed(s); m = CNN(); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-2)
        cnt = np.bincount(yc, minlength=4); w = torch.tensor(np.where(cnt > 0, len(yc) / (2 * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
        for _ in range(300):
            opt.zero_grad(); torch.nn.functional.cross_entropy(m(torch.tensor(Zc)), torch.tensor(yc), weight=w).backward(); opt.step()
        cn.append(m(torch.tensor(Z)).detach().double().numpy())
    out["cnn"] = cn
    return out


def binary(L, y, h, b, cond=None, base=None, cal=False):
    p = decide(L, cond, base, True) if cal else L.argmax(1)
    return dict(bal=float(0.5 * ((p[h] == 0).mean() + (p[b] == 1).mean())), brb=float((p[b] == 1).mean()), fa=float((p[h] != 0).mean()))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])


def main():
    v1 = H.load_module(os.path.join(HERE, "current_v1.py")); W = D.weg(); Mw = D.MACHINES["weg"]
    ld = np.isin(W["load"], (50, 75)); h = ld & (W["depth"] == 0) & (W["rec"] > 25); b = ld & (W["depth"] == 10) & (W["rec"] > 10)
    base = (W["depth"] == 0) & (W["rec"] <= 25); y_w = np.where(W["depth"] == 10, 1, 0)
    Lv1 = H.run(v1.Net, W["X"], Mw)
    m5 = D.mcc5(); t1 = np.isin(m5["rpm"], [1000, 3000]) & (m5["t0"] >= 45) & (m5["y"] >= 0); X1, y1 = m5["X"][t1], m5["y"][t1]
    L = D.liman(); lb = np.zeros(len(L["y"]), bool)
    for l in np.unique(L["load"]):
        g = np.where((L["y"] == 0) & (L["load"] == l))[0]; g = g[np.argsort(L["rid"][g])]; lb[g[:len(g) // 2]] = True
    t2 = np.isin(L["load"], (60, 80, 100)) & ~lb & (L["y"] >= 0); hL, bL = t2 & (L["y"] == 0), t2 & (L["y"] == 1)

    def t1t2(Net):
        p = H.run(Net, X1, D.MACHINES["mcc5"]).argmax(1)
        acc = {D.CLASSES[c]: float((p[y1 == c] == c).mean()) for c in range(4)}
        LL = H.run(Net, L["X"], D.MACHINES["liman"])
        return dict(T1_acc=acc, T1_faults_mean=float(np.mean([acc["BRB"], acc["VU"], acc["SE"]])), T1_bal=H.bal_acc(y1, p, range(4)),
                    T2_cal=binary(LL, None, hL, bL, L["load"], lb, True))

    res = {"v1": dict(T3_uncal=binary(Lv1, None, h, b), T3_cal=binary(Lv1, None, h, b, W["load"], base, True), **t1t2(v1.Net))}
    print("v1", res["v1"], flush=True)
    for llm in LLMS:
        for s in SEEDS:
            path, it = final_path(llm, s); key = f"{llm}_{s}"
            Net = H.load_module(path, v1).Net; Lw = H.run(Net, W["X"], Mw); p = Lw.argmax(1)
            curve = {k: float((p[ld & (W["depth"] == k)] == 1).mean()) for k in range(11)}
            res[key] = dict(final_iter=it, T3_uncal=binary(Lw, None, h, b), T3_cal=binary(Lw, None, h, b, W["load"], base, True),
                            depth_curve_50_75=curve, spearman_3_10=spearman(list(range(3, 11)), [curve[k] for k in range(3, 11)]),
                            load0_brb_alarm={k: float((p[(W["load"] == 0) & (W["depth"] == k)] == 1).mean()) for k in (0, 10)}, **t1t2(Net))
            print(key, res[key]["T3_uncal"], res[key]["T1_faults_mean"], res[key]["T2_cal"], flush=True)
    for s in SEEDS:
        idx = H.case_idxC(s); yc = np.r_[1, np.zeros(5, int)]
        rv = rivals(W["X"][idx], yc, Lv1[idx], W["X"], Lv1, Mw)
        r = {"grad_default": binary(rv["grad_default"], None, h, b), "textbook": binary(rv["textbook"], None, h, b),
             "prototype": binary(rv["prototype"], None, h, b),
             "cnn": {k: float(np.mean([binary(Lc, None, h, b)[k] for Lc in rv["cnn"]])) for k in ("bal", "brb", "fa")},
             "grad_grid": {k: binary(Lg, None, h, b) for k, Lg in rv["grad_grid"].items()}}
        res[f"rivals_{s}"] = r; print("rivales", s, {k: v for k, v in r.items() if k != "grad_grid"}, flush=True)
    best = max(res["rivals_401"]["grad_grid"], key=lambda k: np.mean([res[f"rivals_{s}"]["grad_grid"][k]["bal"] for s in SEEDS]))
    an = {"grad_best_config": best}
    rng = np.random.default_rng(0)
    for llm in LLMS:
        llm_b = np.array([res[f"{llm}_{s}"]["T3_uncal"]["bal"] for s in SEEDS]); a = {}
        a["HC1_brb_gain"] = float(np.mean([res[f"{llm}_{s}"]["T3_uncal"]["brb"] for s in SEEDS]) - res["v1"]["T3_uncal"]["brb"])
        a["HC2_bal_mean"] = float(llm_b.mean())
        for rv in ("grad_default", "textbook", "prototype", "cnn", "grad_best"):
            rb = np.array([res[f"rivals_{s}"]["grad_grid"][best]["bal"] if rv == "grad_best" else res[f"rivals_{s}"][rv]["bal"] for s in SEEDS])
            d = llm_b - rb; bs = [d[rng.integers(0, 5, 5)].mean() for _ in range(NB)]
            a[f"diff_vs_{rv}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], rival_mean=float(rb.mean()))
        a["HC4_T2_drop"] = float(res["v1"]["T2_cal"]["bal"] - np.mean([res[f"{llm}_{s}"]["T2_cal"]["bal"] for s in SEEDS]))
        a["HC4_T1_drop"] = float(res["v1"]["T1_faults_mean"] - np.mean([res[f"{llm}_{s}"]["T1_faults_mean"] for s in SEEDS]))
        a["HC1"] = a["HC1_brb_gain"] >= 0.30; a["HC2"] = a["HC2_bal_mean"] >= 0.70
        a["HC3"] = all(a[f"diff_vs_{rv}"]["ci"][0] > 0 for rv in ("grad_default", "textbook", "prototype", "cnn"))
        a["HC4"] = a["HC4_T2_drop"] <= 0.05 and a["HC4_T1_drop"] <= 0.10
        an[llm] = a; print(llm, json.dumps(a), flush=True)
    res["analysis"] = an
    json.dump(res, open(os.path.join(HERE, "resultsC.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
