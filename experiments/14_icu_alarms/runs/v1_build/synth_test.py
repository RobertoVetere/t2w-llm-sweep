"""Synthetic sanity test for icu_v1.Net. Signals are built from formulas (Gaussian-wave ECG model,
pulse-wave model); nothing is fitted. Usage: python synth_test.py [n_per_class] [seed]"""
import sys
import time

import numpy as np
import torch

from icu_v1 import Net

FS = 250


def g(t, mu, s):
    return np.exp(-0.5 * ((t - mu) / s) ** 2)


def beat_times(t0, t1, rr, jitter, rng):
    ts, t = [], t0
    while t < t1:
        ts.append(t)
        t += rr * (1 + jitter * rng.standard_normal())
    return np.array(ts)


def ecg_from(t, beats, kind, amp, rr):
    y = np.zeros_like(t)
    for b in beats:
        if kind == "sinus":
            y += 0.15 * g(t, b - 0.16, 0.025) - 0.1 * g(t, b - 0.02, 0.008) + 1.0 * g(t, b, 0.010) \
                 - 0.25 * g(t, b + 0.025, 0.010) + 0.3 * g(t, b + 0.25 * np.sqrt(rr), 0.04)
        elif kind == "bbb":  # wide QRS conducted beat (bundle branch block)
            y += 0.15 * g(t, b - 0.18, 0.025) + 0.8 * g(t, b, 0.022) + 0.5 * g(t, b + 0.06, 0.02) \
                 - 0.3 * g(t, b + 0.3 * np.sqrt(rr), 0.05)
        elif kind == "vt":
            y += 1.5 * g(t, b, 0.035) - 0.8 * g(t, b + 0.10, 0.05)
    return amp * y


def pulse_from(t, beats, amps, delay):
    y = np.zeros_like(t)
    for b, a in zip(beats, amps):
        y += a * (g(t, b + delay + 0.10, 0.06) + 0.35 * g(t, b + delay + 0.32, 0.07))
    return y


def make(case, rng, N):
    T = N / FS
    t = np.arange(N) / FS
    hr = rng.uniform(55, 95)
    vt_len = rng.uniform(2.5, 6.0)
    vt_rate = rng.uniform(140, 240)
    t_vt = T - vt_len - rng.uniform(0, 1.0)
    noise_lvl = 0.02
    if case in ("vt", "vt_pulseless", "vt_holter", "vt_noisy"):
        sb = beat_times(rng.uniform(0, 0.5), t_vt, 60 / hr, 0.03, rng)
        vb = beat_times(t_vt, T + 1, 60 / vt_rate, 0.02, rng)
        e1 = ecg_from(t, sb, "sinus", 1, 60 / hr) + ecg_from(t, vb, "vt", 1, 60 / vt_rate)
        e2 = ecg_from(t, sb, "sinus", 0.6, 60 / hr) - ecg_from(t, vb, "vt", 0.7, 60 / vt_rate)
        drop = 0.05 if case == "vt_pulseless" else rng.uniform(0.15, 0.4)
        beats = np.concatenate([sb, vb])
        amps = np.concatenate([np.ones(len(sb)), drop * np.ones(len(vb))])
        if case == "vt_noisy":
            noise_lvl = 0.15
    else:
        rate = hr
        kind = "sinus"
        if case == "sinus_tach":
            rate = rng.uniform(105, 160)
        if case == "bbb":
            kind = "bbb"
        if case == "bbb_tach":
            kind, rate = "bbb", rng.uniform(105, 140)
        beats = beat_times(rng.uniform(0, 0.5), T + 1, 60 / rate, 0.03, rng)
        e1 = ecg_from(t, beats, kind, 1, 60 / rate)
        e2 = ecg_from(t, beats, kind, 0.5, 60 / rate)
        amps = np.ones(len(beats))
        if case == "motion":   # band-limited movement artefact in last seconds, both leads
            n = rng.standard_normal(N)
            k = np.ones(15) / 15
            n = np.convolve(np.convolve(n, k, "same"), k, "same")
            n = n / n.std() * rng.uniform(0.8, 2.5)
            m = (t > T - rng.uniform(3, 6)).astype(float)
            e1 = e1 + n * m
            e2 = e2 + 0.7 * np.roll(n, 7) * m
        if case == "motion_periodic":  # rhythmic movement (e.g. tremor/brushing) 3-5 Hz, one lead
            f = rng.uniform(2.5, 5)
            m = (t > T - 5).astype(float)
            e1 = e1 + 1.5 * np.sin(2 * np.pi * f * t + np.sin(2 * np.pi * 0.3 * t)) * m
        if case == "emg":
            noise_lvl = rng.uniform(0.3, 0.6)
        if case == "low_amp":
            e1 *= 0.05
            e2 *= 0.05
            noise_lvl = 0.03
        if case == "saturate":
            m = (t > T - 4)
            e1 = e1 + m * (5 * np.sign(np.sin(2 * np.pi * 0.7 * t)))
            e1 = np.clip(e1, -3, 3)
    ppg = pulse_from(t, beats, amps, 0.25) * rng.uniform(0.5, 50)
    abp = 70 + 40 * pulse_from(t, beats, amps, 0.18)
    e1 = e1 + noise_lvl * rng.standard_normal(N) + 0.3 * np.sin(2 * np.pi * 0.25 * t)
    e2 = e2 + noise_lvl * rng.standard_normal(N) + 0.2 * np.sin(2 * np.pi * 0.2 * t + 1)
    if case in ("motion", "motion_periodic"):
        ppg = ppg + ppg.std() * 0.5 * rng.standard_normal(N) * (t > T - 3)  # PPG also moved
    gain = rng.uniform(0.3, 3)
    x = np.stack([gain * e1 + rng.uniform(-1, 1), gain * rng.uniform(0.5, 2) * e2, ppg, abp])
    # availability
    if case == "vt_holter":
        x[2:] = 0
    else:
        if rng.random() < 0.5:
            x[3] = 0
        if rng.random() < 0.2:
            x[2] = 0
        if rng.random() < 0.15:
            x[1] = 0
    return x


TRUE = ["vt", "vt_pulseless", "vt_holter", "vt_noisy"]
FALSE = ["sinus", "sinus_tach", "bbb", "bbb_tach", "motion", "motion_periodic", "emg", "low_amp", "saturate"]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(seed)
    net = Net().eval()
    tot_ok = 0
    tot = 0
    for case, N in [(c, n_) for c in TRUE + FALSE for n_ in (1250, 2500, 4000)]:
        X = torch.tensor(np.stack([make(case, rng, N) for _ in range(n)]), dtype=torch.float32)
        with torch.no_grad():
            out = net(X)
        pred = (out[:, 1] > out[:, 0]).numpy()
        want = case in TRUE
        ok = (pred == want).mean()
        tot_ok += (pred == want).sum()
        tot += n
        print(f"{case:16s} N={N:4d} truth={'VT ' if want else 'FA '} correct={ok:5.2f} "
              f"score med={float(out[:, 1].median() * 2):+.2f}")
    print(f"overall {tot_ok / tot:.3f}")
    X = torch.randn(64, 4, 4000)
    t0 = time.time()
    with torch.no_grad():
        net(X)
    print(f"64x4x4000 batch: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
