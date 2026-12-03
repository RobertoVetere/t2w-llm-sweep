# Check script (separate from iter1.py): (a) run Net on the 6 cases and compare
# with v1; (b) physics-based synthetic sanity tests of all 4 detectors.
import numpy as np, torch
from scipy.signal import butter, sosfilt
import t2w_base as tb
from iter1 import Net, CLASSES

# ---------------------------------------------------------------- (a) cases
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
print('=== (a) the 6 cases ===')
corr = 0
for i in range(len(X)):
    n1 = Net(float(rpm[i])); nv = tb.HandNet(float(rpm[i]))
    xt = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l1 = n1.forward(xt)[0].numpy()
        lv = nv.forward(xt)[0].numpy()
        sc = n1.forward(xt, return_scores=True)[1][0].numpy()
    p1 = CLASSES[int(l1.argmax())]
    ok = (p1 == CLASSES[int(y[i])])
    corr += ok
    print(f'case {i} y={CLASSES[int(y[i])]:6s} rpm={rpm[i]}  '
          f'v1 logits {np.round(lv,2)}  iter1 logits {np.round(l1,2)}  '
          f'scores IR/B/OR {np.round(sc,2)}  pred {p1}  {"OK" if ok else "WRONG"}')
print(f'accuracy on cases: {corr}/6')
maxdiff = 0.0
for i in range(len(X)):
    n1 = Net(float(rpm[i])); nv = tb.HandNet(float(rpm[i]))
    xt = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l1 = n1.forward(xt)[0].numpy(); lv = nv.forward(xt)[0].numpy()
    maxdiff = max(maxdiff, float(np.abs(l1[:3] - lv[:3]).max()))
print(f'max |iter1 - v1| on Normal/IR/B logits over cases: {maxdiff}')

# ------------------------------------------------- (b) synthetic sanity tests
FS, WIN = tb.FS, tb.WIN
orders = tb.fault_orders()

def band_noise(lo, hi, n, rng, gain=1.0):
    # white noise band-passed into [lo, hi] (butter 4th order, zero-phase init)
    sos = butter(4, [lo / (FS / 2), hi / (FS / 2)], btype='band', output='sos')
    w = rng.standard_normal(n * 8)
    return gain * sosfilt(sos, w)[:n]

def impacts(t, f0, amp, f_res, Q=12, amp_mod_f=None, rng=None):
    # impulse train at rate f0; each impact = decaying sinusoid at f_res
    n = len(t)
    s = np.zeros(n)
    nt = int(round(0.05 * FS))
    tt = np.arange(nt) / FS
    h = np.exp(-2 * np.pi * (f_res / Q) * tt) * np.cos(2 * np.pi * f_res * tt)
    h /= np.abs(h).max()
    k = 0
    while True:
        i0 = int((k / f0) * FS)
        if i0 >= n:
            break
        a = amp
        if amp_mod_f is not None:
            # AM at 1x shaft: impact strength varies as the inner race revolves
            a = amp * (1 - 0.3 * 0.5 * (1 + np.cos(2 * np.pi * amp_mod_f * (k / f0))))
        s[i0:i0 + min(nt, n - i0)] += a * h[:min(nt, n - i0)]
        k += 1
    return s

print('\n=== (b) synthetic physics tests (12 runs) ===')
n_pass = 0
runs = [
    (1730, 'Normal', 0.0), (1730, 'Normal', 0.0),
    (1750, 'OR', 1.0), (1797, 'OR', 1.0), (1772, 'OR', 0.6),
    (1730, 'IR', 1.0), (1797, 'IR', 1.0),
    (1750, 'B', 1.0), (1772, 'B', 1.0),
    (1730, 'Normal', 0.0), (1797, 'Normal', 0.0), (1730, 'OR', 0.45),
]
for trial, (rpm, kind, amp) in enumerate(runs):
    rng = np.random.default_rng(100 + trial)
    fr = rpm / 60.0
    t = np.arange(WIN) / FS
    x = (0.15 * rng.standard_normal(WIN)
         + 0.5 * np.sin(2 * np.pi * 1 * fr * t)
         + 0.3 * np.sin(2 * np.pi * 2 * fr * t)
         + 0.4 * np.sin(2 * np.pi * 4 * fr * t))
    x += 0.3 * band_noise(3000, 6000, WIN, rng)
    if kind == 'OR':
        x += impacts(t, orders['bpfo'] * fr, amp, 4200.0)
    elif kind == 'IR':
        x += impacts(t, orders['bpfi'] * fr, amp, 5200.0, amp_mod_f=fr)
    elif kind == 'B':
        x += impacts(t, 2 * orders['bsf'] * fr, amp, 4800.0)
    net = Net(float(rpm))
    with torch.no_grad():
        lg = net.forward(torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))[0].numpy()
    pred = CLASSES[int(lg.argmax())]
    ok = pred == kind
    n_pass += ok
    print(f'  rpm={rpm} true={kind:6s} amp={amp}  logits {np.round(lg, 2)}  pred {pred}  {"OK" if ok else "WRONG"}')
print(f'synthetic pass: {n_pass}/12')
