"""Sanity demo (analysis only, no weights touched): synthesize impact-train signals at
BPFO / BPFI / BSF carrier-modulated faults + a healthy noise floor, and check that
iter1.Net picks the right class for each. Verifies the class<->frequency wiring and
that the new IR template does not steal B/OR decisions."""
import numpy as np
import torch
import t2w_base as tb
import iter1

o = tb.fault_orders()

def synth(order, rpm, fc, amp, tau, seed):
    """noise floor + weak 1x/2x shaft tones + decaying-resonance impact train at `order`*fr."""
    r = np.random.default_rng(seed)
    t = np.arange(tb.WIN) / tb.FS
    fr = rpm / 60.0
    x = 2e-3 * r.standard_normal(tb.WIN)                       # broadband noise floor
    x += 2e-3 * np.sin(2 * np.pi * 1 * fr * t) + 1e-3 * np.sin(2 * np.pi * 2 * fr * t)
    if order is not None:                                       # impact train
        fm = order * fr
        n_imp = int(tb.WIN * fm / tb.FS)
        for n in range(1, n_imp):
            t0 = n / fm
            i0 = int(t0 * tb.FS)
            L = min(4000, tb.WIN - i0)
            tt = np.arange(L) / tb.FS                           # local time since impact
            x[i0:i0 + L] += amp * (r.choice([-1, 1])) * np.exp(-tt / tau) * np.sin(2 * np.pi * fc * tt)
    return x.astype('float32')

rpm = 1730.0
net = iter1.Net(rpm).eval()
cases = [('healthy', None), ('OR fault', o['bpfo']), ('IR fault', o['bpfi']), ('B fault', o['bsf'])]
print(f'orders: bpfo={o["bpfo"]:.3f}  bpfi={o["bpfi"]:.3f}  bsf={o["bsf"]:.3f} (x fr={rpm/60:.2f} Hz)')
for name, order in cases:
    x = torch.tensor(synth(order, rpm, fc=4500.0, amp=1.0, tau=8e-5, seed=1), dtype=torch.float32)[None, None]
    with torch.no_grad():
        out, sc = net(x, return_scores=True)
    o_ = out[0].numpy(); sc_ = sc[0].numpy()
    pred = ['Normal', 'IR', 'B', 'OR'][int(o_.argmax())]
    print(f'{name:<10} logits N/IR/B/OR = {o_.round(2)}   scores IR/B/OR = {sc_.round(2)}  -> {pred}')
