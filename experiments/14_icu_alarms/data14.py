"""Exp. 14: cargadores (ver PROTOCOL.md). Todo a 250 Hz, x de forma (4, N): [ECG principal, ECG secundario, PLETH, ABP].
vtac() -> 1231 alarmas (reserva de desarrollo + prueba oficial); holter() -> segmentos del Noise Holter de 5 a 16 s.
Cachés en data/cache14_*.npz. Los huecos (NaN) se ponen a 0."""
import os, glob, re, numpy as np, pandas as pd, wfdb
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "..", "data")
FS = 250; N = 4000; ECG = {"I", "II", "III", "aVR", "aVL", "aVF", "V", "V1", "V2", "V3", "V4", "V5", "V6", "MCL"}


def vtac():
    cache = os.path.join(DATA, "cache14_vtac.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    D = os.path.join(DATA, "VTAC"); ev = pd.read_csv(os.path.join(D, "downloaded_events.csv")).merge(pd.read_csv(os.path.join(D, "event_labels.csv")))
    X, y, split, rec, event, chans = [], [], [], [], [], []
    for _, r in ev.iterrows():
        s = wfdb.rdrecord(os.path.join(D, "waveforms", r.record, r.event), sampfrom=75000 - N, sampto=75000)
        names = list(s.sig_name); sig = np.nan_to_num(s.p_signal.astype(np.float64)); out = np.zeros((4, N), np.float32)
        ecg = [i for i, n in enumerate(names) if n in ECG]
        p = names.index("II") if "II" in names else (ecg[0] if ecg else None)
        sec = [i for i in ecg if names[i] == "V" and i != p] or [i for i in ecg if i != p]
        if p is not None: out[0] = sig[:, p]
        if sec: out[1] = sig[:, sec[0]]
        if "PLETH" in names: out[2] = sig[:, names.index("PLETH")]
        if "ABP" in names: out[3] = sig[:, names.index("ABP")]
        X.append(out); y.append(int(r.decision)); split.append(r.split); rec.append(r.record); event.append(r.event)
        chans.append("|".join(names))
    out = dict(X=np.stack(X), y=np.array(y), split=np.array(split), rec=np.array(rec), event=np.array(event), chans=np.array(chans))
    np.savez(cache, **out); return out


def holter():
    cache = os.path.join(DATA, "cache14_holter.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    D = glob.glob(os.path.join(DATA, "NOISEHOLTER", "noise-holter*", "wfdb_files"))[0]
    X, L, cls, noise, events, seg = [], [], [], [], [], []
    for h in sorted(glob.glob(os.path.join(D, "*.hea"))):
        name = os.path.basename(h)[:-4]; s = wfdb.rdrecord(os.path.join(D, name))
        sig = resample_poly(np.nan_to_num(s.p_signal.astype(np.float64)), FS, s.fs, axis=0)
        if len(sig) < 5 * FS: continue
        sig = sig[-N:]; out = np.zeros((4, N), np.float32); out[:sig.shape[1], N - len(sig):] = sig.T[:2]
        c = [x for x in s.comments if "CLASS:" in x][0]; m = re.search(r"CLASS:(\S+) \| NOISE:(.*) \| EVENTS:(.*)", c)
        X.append(out); L.append(len(sig)); cls.append(m.group(1)); noise.append(m.group(2).strip()); events.append(m.group(3).strip()); seg.append(name)
    out = dict(X=np.stack(X), L=np.array(L), cls=np.array(cls), noise=np.array(noise), events=np.array(events), seg=np.array(seg))
    np.savez(cache, **out); return out


def crop(X, L):
    """Las redes reciben solo la parte con señal (los segmentos cortos del Holter se rellenaron a la izquierda)."""
    return X[:, :, X.shape[2] - L:]
