"""Exp. 13: cargadores de datos (ver PROTOCOL.md). Todo sale a 3200 Hz.

mcc5()     -> ventanas de 4 s de MCC5 (todas las velocidades), con etiqueta, velocidad, inicio en s y nombre de clase.
liman()    -> LIMAN-C (una ventana de 4 s por grabación, tres fases).
weg()      -> motor WEG (último segundo utilizable de cada arranque, una fase).
Las cachés se guardan en data/cache13_*.npz.
"""
import os, glob, zipfile, io, numpy as np, pandas as pd
from scipy.signal import decimate, resample_poly
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
FS = 3200
CLASSES = ["Healthy", "BRB", "VU", "SE"]
MCC5_DIR = os.path.join(DATA, "MCC5", "MCC5-THU Motor", "MCC5-THU Motor_torque_circulation")
MCC5_LABEL = {"health": 0, "broken_bar": 1, "voltage_unbalance_L": 2, "static_eccentricity_L": 3,
              "static_eccentricity_H": 3, "winding_L": -1, "winding_H": -1, "dynamic_eccentricity": -1, "bend": -1}
MACHINES = {"mcc5": dict(P=1, rated_slip=0.04), "liman": dict(P=2, rated_slip=0.073), "weg": dict(P=1, rated_slip=0.042)}


def mcc5():
    cache = os.path.join(DATA, "cache13_mcc5.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    FS0 = 12800; WIN = 4 * FS0; HOP = 2 * FS0
    X, y, rpm, t0, name = [], [], [], [], []
    for c, lab in MCC5_LABEL.items():
        for p in sorted(glob.glob(os.path.join(MCC5_DIR, f"{c}_torque_circulation_40Nm_*rpm_*.csv"))):
            r = int(p.split("_40Nm_")[1].split("rpm")[0])
            d = pd.read_csv(p, header=None, usecols=[2, 6, 7, 8]).to_numpy(np.float64)
            tq, I = d[:, 0], d[:, 1:]
            thr = 0.8 * np.percentile(np.abs(tq), 99)
            for a in range(0, len(d) - WIN + 1, HOP):
                if np.abs(tq[a:a + WIN]).mean() < thr:
                    continue
                w = decimate(I[a:a + WIN], 4, ftype="fir", axis=0, zero_phase=True).T.astype(np.float32)
                X.append(w); y.append(lab); rpm.append(r); t0.append(a / FS0); name.append(c)
            print("mcc5", c, r, flush=True)
    out = dict(X=np.stack(X), y=np.array(y), rpm=np.array(rpm), t0=np.array(t0), name=np.array(name))
    np.savez(cache, **out); return out


def liman():
    cache = os.path.join(DATA, "cache13_liman.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    D = os.path.join(DATA, "LIMANC"); R = pd.read_csv(os.path.join(D, "recordings.csv"))
    zf = zipfile.ZipFile(os.path.join(D, "LIMAN-C_current_measurements_v1.zip")); names = {n.split("current/", 1)[-1]: n for n in zf.namelist() if n.endswith(".csv")}
    lab = {"normal": 0, "rotor bar defect": 1, "bearing defect": -2, "inter-turn short circuits": -3}
    X, y, load, rid, gaps = [], [], [], [], []
    for _, r in R.iterrows():
        ch = []
        for k in (1, 2, 3):
            v = pd.read_csv(io.BytesIO(zf.read(names[r[f"channel_{k}_archive_path"]])), header=0).iloc[:, 2].to_numpy(np.float64)
            ch.append(v)
        A, C = ch[0], ch[1]; B = np.r_[ch[2][1:], np.nan]                 # B = canal 3 desplazado +1 muestra
        M = np.stack([A, B, C]); n_gap = int(np.isnan(M).sum()); t = np.arange(M.shape[1])
        for i in range(3):                                               # huecos cortos: interpolación lineal
            bad = np.isnan(M[i])
            if bad.any():
                M[i, bad] = np.interp(t[bad], t[~bad], M[i, ~bad])
        X.append(resample_poly(M, 25, 32, axis=1).astype(np.float32)); y.append(lab[r["state"]])
        load.append(int(r["load_condition"])); rid.append(r["recording_id"]); gaps.append(n_gap)
    out = dict(X=np.stack(X), y=np.array(y), load=np.array(load), rid=np.array(rid), gaps=np.array(gaps))
    np.savez(cache, **out); return out


def weg():
    cache = os.path.join(DATA, "cache13_weg.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    from scipy.io import loadmat
    D = os.path.join(DATA, "WEGBAR"); R = pd.read_csv(os.path.join(D, "record_index.csv"))
    zf = zipfile.ZipFile(os.path.join(D, "drilled_bar_startups.zip"))
    bad = R.anomalous_start | R.run_up_unfinished_at_5s | R.switching_spike | ~R.run_up_time_reliable
    steady = ((R.current_onset_ms / 1000 + R.run_up_time_s + 0.2) * FS).to_numpy()
    X, depth, load, rec = [], [], [], []
    for i, r in R.iterrows():
        end = int(r.usable_until_sample)
        if bad[i] or end - steady[i] < FS:
            continue
        v = loadmat(io.BytesIO(zf.read(r.file)))["I"].ravel() / 0.1
        X.append(v[end - FS:end][None].astype(np.float32)); depth.append(int(r.depth_mm)); load.append(int(r.load_setting_pct)); rec.append(int(r.record))
    out = dict(X=np.stack(X), depth=np.array(depth), load=np.array(load), rec=np.array(rec))
    np.savez(cache, **out); return out
