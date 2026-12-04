"""Exp. 15: evaluación (ver PROTOCOL.md). python eval15.py [--provisional] -> results15.json
T1 = banco ferroviario CITEF (sin calibrar, principal; calibrada, secundaria); T2 = WUST y T3 = Aalen 6314 (regla de
alarma del exp. 09, principal). Red final de cada sandbox = última iteración aceptada."""
import os, sys, io, re, csv, json, zipfile, math, numpy as np, torch
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
from scipy.stats import kurtosis
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "13_second_domain"))
import harness15 as H, data15 as D                                     # noqa: E402
from eval13A import decide                                             # noqa: E402
RUNS = os.path.join(HERE, "runs"); DATA = D.DATA; NB_ = 10000
TASKS = {"OR": ([601, 602, 603, 604, 605], ["opus"]), "IR": ([611, 612, 613, 614, 615], ["opus"]),
         "B": ([621, 622, 623, 624, 625], ["opus", "sonnet"])}
GRID = [(lr, st, wd) for lr in (1e-3, 1e-2, 1e-1) for st in (100, 300, 1000) for wd in (0.0, 1e-2)]; DEFAULT = "0.01_300_0.01"
ORD = np.arange(0.2, 12.0001, 0.02)
GEOM = {"T1": D.GEOM_CITEF, "T2": (13, 6.0 / 25.4, 40.0 / 25.4, 0.0), "T3": (8, 1.0, 110.0 / 25.4, 0.0)}


# ------------------------------------------------------------------ datos limpios (ventanas de 4 s a 48 kHz)
def wust():
    cache = os.path.join(DATA, "cache15_wust.npz")
    if os.path.exists(cache):
        z = np.load(cache); return {k: z[k] for k in z.files}
    zf = zipfile.ZipFile(os.path.join(DATA, "CRB", "data.zip")); root = "The WUST Cylindrical Roller Bearing Vibration Dataset/"
    meta = list(csv.DictReader(io.TextIOWrapper(zf.open(root + "metadata.csv"), encoding="utf-8-sig")))
    code = {"N": 0, "IR": 1, "B": 2, "OR": 3}; X, y, rpm, cond = [], [], [], []
    for m in meta:
        if m["fault_type"] not in code: continue
        raw = zf.open(root + m["relative_file_path"]).read(12 * 20000 * 24)
        v = np.array(raw.split()[: 12 * 20000], dtype=np.float64); v = resample_poly(v - v.mean(), 12, 5)
        for i in range(len(v) // D.WIN):
            X.append(v[i * D.WIN:(i + 1) * D.WIN].astype(np.float32)); y.append(code[m["fault_type"]])
            rpm.append(int(m["speed_rpm"])); cond.append(f'{m["load"]}_{m["speed_rpm"]}')
    out = dict(X=np.stack(X)[:, None], y=np.array(y), rpm=np.array(rpm), cond=np.array(cond)); np.savez(cache, **out); return out


def aalen():
    cache = os.path.join(DATA, "cache15_aalen.npz")
    if os.path.exists(cache):
        z = np.load(cache); return {k: z[k] for k in z.files}
    zf = zipfile.ZipFile(os.path.join(DATA, "AALEN", "6314_51k.zip")); code = {"Healthy": 0, "IR": 1, "OR": 3}; groups = {}
    for name in sorted(zf.namelist()):
        m = re.match(r"51,2kHz/(\d+Nm)_(\d+)RPM/(\w+)/(\d{3})_", name)
        if not m or m.group(3) not in code or int(m.group(4)) > 20: continue
        groups.setdefault((m.group(1), int(m.group(2)), m.group(3)), []).append(name)
    X, y, rpm, cond = [], [], [], []
    for (tq, r, c), names in sorted(groups.items()):
        v = np.concatenate([np.loadtxt(io.TextIOWrapper(zf.open(n)), skiprows=1) for n in sorted(names)])
        v = resample_poly(v - v.mean(), 15, 16)
        for i in range(len(v) // D.WIN):
            X.append(v[i * D.WIN:(i + 1) * D.WIN].astype(np.float32)); y.append(code[c]); rpm.append(r); cond.append(f"{tq}_{r}")
    out = dict(X=np.stack(X)[:, None], y=np.array(y), rpm=np.array(rpm), cond=np.array(cond)); np.savez(cache, **out); return out


def baseline_first_quarter(y, cond):
    base = np.zeros(len(y), bool)
    for c in np.unique(cond):
        h = np.where((cond == c) & (y == 0))[0]; base[h[: max(1, len(h) // 4)]] = True
    return base


# ------------------------------------------------------------------ rasgos de los rivales
def zrep(X, rpm):
    sos = butter(4, (2000, 15000), "bandpass", fs=48000, output="sos"); out = np.zeros((len(X), len(ORD)), np.float32)
    for i in range(len(X)):
        e = np.abs(hilbert(sosfiltfilt(sos, X[i, 0].astype(np.float64)))); e -= e.mean()
        S = np.abs(np.fft.rfft(e)); f = np.fft.rfftfreq(len(e), 1 / 48000) / (rpm[i] / 60)
        s = np.interp(ORD, f, S); out[i] = np.log(s / np.median(s) + 1e-9)
    return out


def kurt(X):
    sos = butter(4, (2000, 15000), "bandpass", fs=48000, output="sos")
    return np.array([kurtosis(sosfiltfilt(sos, x[0].astype(np.float64))) for x in X])


class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__(); A = torch.nn
        self.c = A.Sequential(A.Conv1d(1, 8, 9, padding=4), A.ReLU(), A.Conv1d(8, 16, 9, padding=4), A.ReLU()); self.l = A.Linear(16, 4)

    def forward(self, z): return self.l(self.c(z[:, None]).amax(-1))


def rivals(task, seed, sets):
    """sets: dict nombre -> (Z, K, Ldep). Devuelve logits de cada rival en cada conjunto."""
    c = H.CLS[task]; d = D.citef(); idx = H.case_idx(task, seed); yc = d["y"][idx]
    Zc = zrep(d["X"][idx], d["rpm"][idx]); H.set_geom([BASE], GEOM["T1"]); Lc = H.run(BASE.Net, d["X"][idx], d["rpm"][idx])
    out = {k: {} for k in sets}
    Ws = {}
    for lr, st, wd in GRID:
        torch.manual_seed(0); W = torch.zeros(4, len(ORD), requires_grad=True); opt = torch.optim.Adam([W], lr, weight_decay=wd)
        for _ in range(st):
            opt.zero_grad(); torch.nn.functional.cross_entropy(torch.tensor(Lc, dtype=torch.float32) + torch.tensor(Zc) @ W.T, torch.tensor(yc)).backward(); opt.step()
        Ws[f"{lr}_{st}_{wd}"] = W.detach().double().numpy()
    cnns = []
    for s in range(5):
        torch.manual_seed(s); m = CNN(); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-2)
        cnt = np.bincount(yc, minlength=4); w = torch.tensor(np.where(cnt > 0, len(yc) / (2 * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
        for _ in range(300):
            opt.zero_grad(); torch.nn.functional.cross_entropy(m(torch.tensor(Zc)), torch.tensor(yc), weight=w).backward(); opt.step()
        cnns.append(m.eval())
    cos = lambda A, b: (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b) + 1e-12)
    for k, (Z, K, Ld) in sets.items():
        out[k]["grad"] = {g: Ld + Z @ W.T for g, W in Ws.items()}
        L = Ld.copy(); fire = (Ld.argmax(1) == 0) & (K > 1.0); L[fire, c] = L[fire].max(1) + 1.0; out[k]["kurtosis"] = L
        L = Ld.copy(); dd = cos(Z, Zc[0]) - cos(Z, Zc[1:].mean(0)); fire = (Ld.argmax(1) == 0) & (dd > 0)
        L[fire, c] = L[fire].max(1) + 1.0; out[k]["prototype"] = L
        with torch.no_grad(): out[k]["cnn"] = [m(torch.tensor(Z)).double().numpy() for m in cnns]
    return out


# ------------------------------------------------------------------ métricas
def metrics(L, y, c, cond=None, base=None, cal=False, keep=None):
    keep = np.ones(len(y), bool) if keep is None else keep
    p = decide(L, cond, base, True) if cal else L.argmax(1)
    h, t = keep & (y == 0), keep & (y == c)
    r = dict(fa=float((p[h] != 0).mean()), hit=float((p[t] == c).mean()) if t.any() else None)
    r["bal"] = float(0.5 * ((p[h] == 0).mean() + (p[t] == c).mean())) if t.any() else None
    r["other_hits"] = {H.NAMES[k]: float((p[keep & (y == k)] == k).mean()) for k in (1, 2, 3) if k != c and (keep & (y == k)).any()}
    if (keep & (y == 4)).any(): r["combined_or_b_hit"] = float(np.isin(p[keep & (y == 4)], [2, 3]).mean())
    return r


def final_net(task, llm, seed):
    dd = os.path.join(RUNS, f"{task}_{llm}_s{seed}")
    for it in (2, 1):
        c = os.path.join(dd, f"check_iter{it}.json")
        if os.path.exists(c) and json.load(open(c))["status"] == "accepted": return os.path.join(dd, f"iter{it}.py"), it
    return None, 0


def boot_ci(a, b, rng):
    d = np.array(a) - np.array(b); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB_)]
    return dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def main():
    global BASE
    BASE = H.load_module(H.BASE); rng = np.random.default_rng(0)
    d1 = D.citef(); p = os.path.join(DATA, "cache15_citef_X.npy")
    if not os.path.exists(p): np.save(p, d1["X"])
    d1["X"] = np.load(p, mmap_mode="r"); D.citef = lambda: d1                # una sola copia, en disco
    t1 = D.t1_mask(d1)
    cond1 = np.array([f"{s}_{r}" for s, r in zip(d1["study"], d1["rpm"])])
    base1 = (d1["y"] == 0) & (d1["rep"] == 1)                          # línea base de T1 calibrada: F0, repetición 1
    w, a = wust(), aalen()
    for nm, dd in (("wust", w), ("aalen", a)):                        # X en disco (mmap) para no agotar la memoria
        p = os.path.join(DATA, f"cache15_{nm}_X.npy")
        if not os.path.exists(p): np.save(p, dd["X"])
        dd["X"] = np.load(p, mmap_mode="r"); print("datos", d1["X"].shape, w["X"].shape, a["X"].shape, flush=True)
    sets = {"T1": (d1["X"][t1], d1["y"][t1], d1["rpm"][t1], cond1[t1], base1[t1]),
            "T2": (w["X"], w["y"], w["rpm"], w["cond"], baseline_first_quarter(w["y"], w["cond"])),
            "T3": (a["X"], a["y"], a["rpm"], a["cond"], baseline_first_quarter(a["y"], a["cond"]))}
    dep, feats = {}, {}
    for k, (X, y, rpm, cond, base) in sets.items():
        H.set_geom([BASE], GEOM[k]); dep[k] = H.run(BASE.Net, X, rpm); feats[k] = (zrep(X, rpm), kurt(X), dep[k]); print("rasgos", k, flush=True)
    res = {"deployed": {}}
    def score(k, L, c):
        X, y, rpm, cond, base = sets[k]
        if k == "T1":
            return dict(uncal=metrics(L, y, c), cal=metrics(L, y, c, cond, base, True, keep=~base))
        return dict(cal=metrics(L, y, c, cond, base, True, keep=~base), uncal=metrics(L, y, c, keep=~base))
    for task, (seeds, llms) in TASKS.items():
        c = H.CLS[task]; res["deployed"][task] = {k: score(k, dep[k], c) for k in sets}
        riv = {s: rivals(task, s, feats) for s in seeds}
        for s in seeds:
            for name in ("kurtosis", "prototype"):
                res.setdefault(f"rival_{name}", {}).setdefault(task, {})[s] = {k: score(k, riv[s][k][name], c) for k in sets}
            res.setdefault("rival_grad_default", {}).setdefault(task, {})[s] = {k: score(k, riv[s][k]["grad"][DEFAULT], c) for k in sets}
            res.setdefault("rival_grad_grid", {}).setdefault(task, {})[s] = {g: {k: score(k, riv[s][k]["grad"][g], c)["cal" if k != "T1" else "uncal"]["bal"] for k in sets} for g in riv[s]["T1"]["grad"]}
            cn = [{k: score(k, riv[s][k]["cnn"][j], c) for k in sets} for j in range(5)]
            res.setdefault("rival_cnn", {}).setdefault(task, {})[s] = cn
        for llm in llms:
            for s in seeds:
                path, it = final_net(task, llm, s); r = dict(final_iter=it)
                for k, (X, y, rpm, cond, base) in sets.items():
                    H.set_geom([BASE], GEOM[k]); Net = H.load_module(path, BASE).Net
                    try:
                        r[k] = score(k, H.run(Net, X, rpm), c)
                    except Exception as e:                            # noqa: BLE001
                        r[k] = dict(error=repr(e)[:300])
                res.setdefault(f"llm_{llm}", {}).setdefault(task, {})[s] = r
                json.dump(res, open(os.path.join(HERE, "results15_partial.json"), "w"), indent=1)
                print(task, llm, s, it, {k: (r[k].get("uncal" if k == "T1" else "cal", {}) or {}).get("bal") if "error" not in r[k] else "ERROR" for k in sets}, flush=True)
    # análisis de hipótesis
    an = {}
    key = lambda k: "uncal" if k == "T1" else "cal"
    def bal_of(entry, k):
        e = entry.get(k, {}); return None if "error" in e else e[key(k)]["bal"]
    for task, (seeds, llms) in TASKS.items():
        best = max(res["rival_grad_grid"][task][seeds[0]], key=lambda g: np.mean([res["rival_grad_grid"][task][s][g]["T1"] for s in seeds]))
        for llm in llms:
            A = {}; L = res[f"llm_{llm}"][task]
            for k in sets:
                lb = [bal_of(L[s], k) for s in seeds]
                if any(v is None for v in lb): A[k] = "error o clase ausente"; continue
                Ak = dict(bal_mean=float(np.mean(lb)), hit_mean=float(np.mean([L[s][k][key(k)]["hit"] for s in seeds])),
                          fa_mean=float(np.mean([L[s][k][key(k)]["fa"] for s in seeds])), deployed_hit=res["deployed"][task][k][key(k)]["hit"])
                rivs = {"grad_default": [res["rival_grad_default"][task][s][k][key(k)]["bal"] for s in seeds],
                        "kurtosis": [res["rival_kurtosis"][task][s][k][key(k)]["bal"] for s in seeds],
                        "prototype": [res["rival_prototype"][task][s][k][key(k)]["bal"] for s in seeds],
                        "cnn": [np.mean([res["rival_cnn"][task][s][j][k][key(k)]["bal"] for j in range(5)]) for s in seeds],
                        "grad_best": [res["rival_grad_grid"][task][s][best][k] for s in seeds]}
                Ak["vs"] = {n: dict(rival_mean=float(np.mean(v)), **boot_ci(lb, v, rng)) for n, v in rivs.items()}
                A[k] = Ak
            hyp = {}
            if isinstance(A["T1"], dict):
                hyp["H1"] = A["T1"]["hit_mean"] - A["T1"]["deployed_hit"] >= 0.30; hyp["H2"] = A["T1"]["fa_mean"] <= 0.10
                hyp["H3"] = all(A["T1"]["vs"][n]["ci"][0] > 0 for n in ("grad_default", "kurtosis", "prototype", "cnn"))
            for k in ("T2", "T3"):
                if isinstance(A[k], dict):
                    hyp[f"H4_{k}"] = (A[k]["hit_mean"] > (A[k]["deployed_hit"] or 0)) and all(A[k]["vs"][n]["ci"][0] > 0 for n in ("grad_default", "kurtosis", "prototype", "cnn"))
            A["hypotheses"] = hyp; A["grad_best_config"] = best; an[f"{task}_{llm}"] = A; print(task, llm, json.dumps(hyp), flush=True)
    res["analysis"] = an
    out = "results15_provisional.json" if "--provisional" in sys.argv else "results15.json"
    json.dump(res, open(os.path.join(HERE, out), "w"), indent=1)


if __name__ == "__main__":
    main()
