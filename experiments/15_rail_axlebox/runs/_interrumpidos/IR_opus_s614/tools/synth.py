# synthetic sanity check (not used to set any parameter): impulse trains through a resonance + noise
import sys, math, numpy as np, torch
sys.path.insert(0, '/tmp/wsp15/IR_opus_s614')
import t2w_base as b, importlib
rng = np.random.default_rng(0)
FS = 48000; N = 192000
def sig(kind, rpm, snr_amp=1.0, fres=8000):
    fr = rpm / 60; o = b.fault_orders(); t = np.arange(N) / FS
    x = np.zeros(N)
    slip = 1 + rng.uniform(-0.01, 0.015)
    if kind != 'N':
        f = {'IR': o['bpfi'], 'B': 2 * o['bsf'], 'OR': o['bpfo']}[kind] * fr * slip
        T = 1 / f; tk = np.arange(rng.uniform(0, T), N / FS, T)
        tk = tk + rng.normal(0, 0.005 * T, len(tk))
        if kind == 'IR': a = 1 + 0.9 * np.cos(2 * np.pi * fr * tk)
        elif kind == 'B': a = 1 + 0.9 * np.cos(2 * np.pi * o['ftf'] * fr * tk)
        else: a = np.ones(len(tk))
        L = 400; tt = np.arange(L) / FS; h = np.exp(-800 * tt) * np.sin(2 * np.pi * fres * tt)
        for ti, ai in zip(tk, a):
            i = int(ti * FS)
            if 0 <= i < N - L: x[i:i + L] += ai * h
        x *= snr_amp / (x.std() + 1e-12)
    x += 1.0 * rng.normal(0, 1, N) + 2 * np.sin(2 * np.pi * fr * t)
    # random rail impacts (non periodic)
    for i in rng.integers(0, N - 2000, 5): x[i:i + 2000] += 8 * rng.normal(0, 1, 2000) * np.exp(-np.arange(2000) / 300)
    return (0.005 * x).astype(np.float32)
def run(modname, geoms, rpms, amps, reps=3):
    for g in geoms:
        b.NB, b.DBALL, b.DPITCH, b.ANG = g
        import t2w_base; importlib.reload
        m = importlib.import_module(modname)
        for rpm in rpms:
            net = m.Net(rpm)
            for amp in amps:
                res = {}
                for kind in ['N', 'IR', 'B', 'OR']:
                    X = torch.tensor(np.stack([sig(kind, rpm, amp)[None] for _ in range(reps)]))
                    with torch.no_grad(): p = net(X).argmax(1).numpy()
                    res[kind] = ''.join('NIBO'[i] for i in p)
                print(modname, g[0], rpm, amp, res, flush=True)
geoms = [(15, 0.17944, 1.0, math.radians(12.3)), (9, 0.3126, 1.537, 0.0)]
run(sys.argv[1], geoms, [200, 500, 2000], [float(a) for a in sys.argv[2:]] or [0.5, 1.0])
