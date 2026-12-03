"""Exp. 13, paso 0 (viabilidad, solo MCC5): ¿se ven en la corriente las firmas clásicas de cada avería eléctrica?

Nota: el artículo del conjunto dice 2 pares de polos, pero en los datos la fundamental de la corriente está justo por
encima de la frecuencia de giro (33,4 Hz a 32,7 Hz de giro): el motor se comporta como de 1 par de polos. Se usa P = 1.
No es una prueba del método: solo mira si la física de libro aparece en estos datos (motor con variador).
Por cada fichero: tramos de 8 s con el par por encima del 80 % de su máximo; en cada tramo se mide
  - f (fundamental de la corriente de la fase A) y la velocidad (pulso de fase, 1 por vuelta) -> deslizamiento s;
  - barra rota: nivel (dB respecto a la fundamental) de las bandas a (1 - 2s)f y (1 + 2s)f, y del suelo de ruido cercano;
  - secuencia inversa: |I2| / |I1| con los fasores de las tres fases a la frecuencia f;
  - excentricidad: nivel de las bandas a f - fr y f + fr (fr: frecuencia de giro).
  python feasibility.py [--quick]
"""
import os, sys, glob, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "data", "MCC5", "MCC5-THU Motor", "MCC5-THU Motor_torque_circulation")
FS = 12800; P = 1; WIN = 8 * FS; HOP = 4 * FS
QUICK = "--quick" in sys.argv
CLASSES = ["health", "broken_bar", "winding_L", "winding_H", "voltage_unbalance_L", "static_eccentricity_L",
           "static_eccentricity_H", "dynamic_eccentricity", "bend"]
A = np.exp(2j * np.pi / 3)


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def analyse(path):
    d = np.loadtxt(path, delimiter=",", usecols=(1, 2, 6, 7, 8))
    k, tq, I = d[:, 0], d[:, 1], d[:, 2:]
    thr = (k.max() + k.min()) / 2; up = np.where((k[1:] > thr) & (k[:-1] <= thr))[0]
    tq_hi = 0.8 * np.percentile(np.abs(tq), 99)
    out = []
    for a in range(0, len(d) - WIN, HOP):
        b = a + WIN
        if np.abs(tq[a:b]).mean() < tq_hi:
            continue
        e = up[(up >= a) & (up < b)]
        if len(e) < 10:
            continue
        rpm = 60.0 * FS / np.median(np.diff(e)); fr = rpm / 60
        w = np.hanning(WIN); n = 8 * WIN                                 # relleno con ceros: rejilla de 1/64 Hz
        F = np.fft.rfft((I[a:b] - I[a:b].mean(0)) * w[:, None], n=n, axis=0); fq = np.fft.rfftfreq(n, 1 / FS)
        mag = np.abs(F[:, 0])
        sel = (fq > fr * P * 0.98) & (fq < fr * P * 1.15)                   # la fundamental está justo por encima de P·fr
        i0 = np.where(sel)[0][np.argmax(mag[sel])]; f = fq[i0]; s = 1 - P * fr / f
        ref = mag[i0]
        def level(fc, half=0.25):
            m = (fq > fc - half) & (fq < fc + half)
            return db(mag[m].max() / ref)
        def floor(fc):
            m = ((fq > fc - 3) & (fq < fc - 1)) | ((fq > fc + 1) & (fq < fc + 3))
            return db(np.median(mag[m]) / ref)
        ph = F[i0]                                                          # fasores de las tres fases a f
        i1 = abs(ph[0] + A * ph[1] + A * A * ph[2]); i2 = abs(ph[0] + A * A * ph[1] + A * ph[2])
        out.append(dict(rpm=rpm, f=f, s=s, brb_lo=level((1 - 2 * s) * f), brb_hi=level((1 + 2 * s) * f),
                        floor=floor((1 - 2 * s) * f), neg_seq=min(i1, i2) / max(i1, i2),
                        ecc_lo=level(f - fr), ecc_hi=level(f + fr), ecc_floor=floor(f - fr)))
        if QUICK:
            break
    return out


def main():
    res = {}
    for c in CLASSES:
        for p in sorted(glob.glob(os.path.join(D, f"{c}_torque_circulation_40Nm_*rpm_*.csv"))):
            rpm_nom = p.split("_40Nm_")[1].split("rpm")[0]
            if QUICK and rpm_nom != "2000":
                continue
            W = analyse(p)
            if W:
                res.setdefault(c, {})[rpm_nom] = {key: float(np.mean([w[key] for w in W])) for key in W[0]} | {"n_windows": len(W)}
            print(c, rpm_nom, len(W), flush=True)
    json.dump(res, open(os.path.join(HERE, "feasibility_quick.json" if QUICK else "feasibility.json"), "w"), indent=1)
    print(f"\n{'clase':24s} {'rpm':>5s} {'s %':>5s} {'BRB-':>6s} {'BRB+':>6s} {'suelo':>6s} {'I2/I1 %':>8s} {'f-fr':>6s} {'f+fr':>6s} {'suelo':>6s}")
    for c, byr in res.items():
        for r, v in sorted(byr.items(), key=lambda x: int(x[0])):
            print(f"{c:24s} {r:>5s} {100 * v['s']:5.2f} {v['brb_lo']:6.1f} {v['brb_hi']:6.1f} {v['floor']:6.1f} {100 * v['neg_seq']:8.2f} "
                  f"{v['ecc_lo']:6.1f} {v['ecc_hi']:6.1f} {v['ecc_floor']:6.1f}")


if __name__ == "__main__":
    main()
