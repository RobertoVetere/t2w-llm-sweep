"""Exp. 15, paso 0b (viabilidad, UPM-CITEF): ¿se ven las frecuencias de avería en el espectro de envolvente?
Para cada fichero: Rod_1, banda 2-15 kHz (y 0,5-5 kHz), envolvente de Hilbert, espectro de 20 s. Nivel en cada orden
de avería (máximo en ±1 % de f) dividido por la mediana local (±10 % sin el pico). python physics_check15.py"""
import os, glob, re, json, numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "UPMCITEF")
ORD = {"BPFO": 6.1852, "BPFI": 8.8148, "BSF": 2.7015, "2BSF": 5.4030, "FTF": 0.4123}
out = []
for f in sorted(glob.glob(os.path.join(DATA, "*", "*.mat"))):
    m = re.match(r"\d+_(\d+)_S1_([A-Z]+)_F(\d)_R(\d)", os.path.basename(f))
    if m.group(4) != "1": continue
    rpm = int(m.group(1)); fr = rpm / 60; x = loadmat(f)["Rod_1"].ravel().astype(float); fs = 40000; x = x[:20 * fs] - x[:20 * fs].mean()
    row = dict(file=os.path.basename(f), rpm=rpm, comp=m.group(2), lev=int(m.group(3)), rms=float(x.std()))
    for band in [(2000, 15000), (500, 5000)]:
        e = np.abs(hilbert(sosfiltfilt(butter(4, band, "bandpass", fs=fs, output="sos"), x))); e -= e.mean()
        S = np.abs(np.fft.rfft(e)); fq = np.fft.rfftfreq(len(e), 1 / fs)
        for k, o in ORD.items():
            fc = o * fr; w = max(0.01 * fc, 0.15); pk = S[(fq > fc - w) & (fq < fc + w)].max()
            loc = S[((fq > fc * 0.9) & (fq < fc * 0.98)) | ((fq > fc * 1.02) & (fq < fc * 1.1))]
            row[f"{k}_{band[0]}"] = float(pk / np.median(loc))
    out.append(row)
json.dump(out, open("physics_check15.json", "w"), indent=1)
keys = [k for k in out[0] if "_" in k and k[0] in "B2F"]
print(f"{'fichero':26s} rms   " + " ".join(f"{k:>11s}" for k in keys))
for r in out: print(f"{r['file'][:26]:26s} {r['rms']:.3f} " + " ".join(f"{r[k]:11.1f}" for k in keys))
