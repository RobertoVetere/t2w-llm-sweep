"""Análisis de sensibilidad del exp. 07 en WUST (ver PROTOCOL.md)."""
import os, sys, io, csv, json, zipfile, numpy as np, torch
from scipy.signal import resample_poly
from math import gcd
HERE = os.path.dirname(os.path.abspath(__file__))
E6 = os.path.join(HERE, "..", "06_automated_loop")
sys.path[:0] = [E6]
import eval_06 as E                                                  # noqa: E402
from targets import mark_baseline, DATA                              # noqa: E402
from common import dataset, feedback_idx                             # noqa: E402
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
GEOMS = {"neu_6_40": (13, 6.0 / 25.4, 40.0 / 25.4), "fag_7.5_38.5": (13, 7.5 / 25.4, 38.5 / 25.4)}
FS = 20000; WIN = 24000
QUICK = os.environ.get("T2W_QUICK") == "1"          # prueba rápida: 1 sorteo, 1 semilla, 8-16 s


def load_raw(max_s=40):
    zf = zipfile.ZipFile(os.path.join(DATA, "CRB", "data.zip")); root = "The WUST Cylindrical Roller Bearing Vibration Dataset/"
    meta = list(csv.DictReader(io.TextIOWrapper(zf.open(root + "metadata.csv"), encoding="utf-8-sig")))
    code = {"N": 0, "IR": 1, "B": 2, "OR": 3}; recs = []
    for m in meta:
        if m["fault_type"] not in code or m["trial"] != "1":
            continue
        raw = zf.open(root + m["relative_file_path"]).read(max_s * FS * 24)
        v = np.array(raw.split()[: max_s * FS], dtype=np.float32); v -= v.mean()
        recs.append(dict(y=code[m["fault_type"]], rpm=int(m["speed_rpm"]), cond=f'{m["load"]}_{m["speed_rpm"]}', sig=v))
    return recs


def windows_for(recs, long_windows, max_s):
    X, y, rpm, cond = [], [], [], []
    for r in recs:
        k = max(1, 1500 // r["rpm"]) if long_windows else 1
        fs_t = 48000 // k; g = gcd(fs_t, FS)
        s = resample_poly(r["sig"][: max_s * FS], fs_t // g, FS // g).astype(np.float32)
        for i in range(len(s) // WIN):
            X.append(s[i * WIN:(i + 1) * WIN]); y.append(r["y"]); rpm.append(r["rpm"] * k); cond.append(r["cond"])
    y, cond = np.array(y), np.array(cond)
    return np.stack(X), y, np.array(rpm), cond, mark_baseline(y, cond)


def evaluate(X, y, rpm, cond, base, geom, grad, loops):
    E.PV.set_geometry(*geom)
    scale = np.ones(len(y), np.float32)
    for c in np.unique(cond):
        scale[cond == c] = E.A_HEALTHY_CWRU / float(np.median(E.level_A(X[(cond == c) & base])))
    te = ~base; X = X[te]; Xs = X * scale[te][:, None]; y, rpm, cond = y[te], rpm[te], cond[te]
    speed = np.array([c.split("_")[1] for c in cond])
    def M(p):
        m = E.metrics(y, p); m["by_speed"] = {s: E.metrics(y[speed == s], p[speed == s])["balanced_acc"] for s in sorted(set(speed), key=int)}
        return m
    R = {"n": int(len(y)), "per_class_n": np.bincount(y, minlength=4).tolist(), "v1": M(E.predict_net(E.handnet.HandNet, X, rpm, "v1")), "draws": {}}
    Z = E.spectra(X).astype(np.float32)
    for k in E.DRAWS:
        Net = E.H.load_net(loops[k]); D = {"loop_baseline": M(E.predict_net(Net, Xs, rpm, f"draw{k}"))}
        D["hand_ft"] = []
        for h in grad[k]["hand_ft"]:
            h.G = {int(r): E.PV.gather_fixed(int(r), h.S) for r in np.unique(rpm)}; p = np.zeros(len(y), int)
            with torch.no_grad():
                for r in np.unique(rpm):
                    mm = rpm == r; p[mm] = h(torch.tensor(Z[mm]), int(r)).argmax(1).numpy()
            D["hand_ft"].append(M(p))
        D["cnn_baseline"] = []
        for net, mu, sd in grad[k]["cnn"]:
            with torch.no_grad():
                p = np.concatenate([net((torch.tensor(Xs[i:i + 256][:, None]) - mu) / sd).argmax(1).numpy() for i in range(0, len(Xs), 256)])
            D["cnn_baseline"].append(M(p))
        R["draws"][k] = D
    mean = lambda key: float(np.mean([np.mean([x["balanced_acc"] for x in R["draws"][k][key]]) if isinstance(R["draws"][k][key], list)
                                      else R["draws"][k][key]["balanced_acc"] for k in E.DRAWS]))
    R["summary"] = {"loop_baseline": mean("loop_baseline"), "hand_ft": mean("hand_ft"), "cnn_baseline": mean("cnn_baseline"),
                    "v1": R["v1"]["balanced_acc"]}
    E.PV.set_geometry(*E.CWRU_GEOM)
    return R


def main():
    if QUICK: E.DRAWS = [1]
    Xc, yc, rc, _, _ = dataset(); grad = {}
    for k in E.DRAWS:                                                 # mismos modelos que en el exp. 06 (semillas fijas)
        tr = feedback_idx(k); Zc = E.spectra(Xc[tr]).astype(np.float32); idx = np.arange(len(tr)); g = {"hand_ft": [], "cnn": []}
        for s in range(1 if QUICK else 5):
            np.random.seed(s); g["hand_ft"].append(E.PV.train_head(Zc, yc[tr], rc[tr], idx, True, s))
            np.random.seed(s); g["cnn"].append(E.PV.train_cnn(Xc, yc, tr, s))
        grad[k] = g; print("gradiente sorteo", k, flush=True)
    loops = {k: E.H.final_net_path(k) for k in E.DRAWS}
    recs = load_raw(16 if QUICK else 40); out = {}
    only = os.environ.get("T2W_VARIANTS")
    for vname, long_w, gname, max_s in [("V0", False, "neu_6_40", 20), ("V1", False, "fag_7.5_38.5", 20),
                                        ("V2", True, "neu_6_40", 40), ("V3", True, "fag_7.5_38.5", 40)]:
        if only and vname not in only.split(","): continue
        if QUICK: max_s = max_s // 2.5 if max_s == 40 else 8; max_s = int(max_s)
        X, y, rpm, cond, base = windows_for(recs, long_w, max_s)
        out[vname] = evaluate(X, y, rpm, cond, base, GEOMS[gname], grad, loops)
        out[vname]["config"] = {"long_windows": long_w, "geometry": gname, "max_s": max_s}
        print(vname, json.dumps(out[vname]["summary"]), flush=True)
        del X; json.dump({"variants": out, "failures": E.FAILS}, open(os.path.join(HERE, "results_quick.json" if QUICK else "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
