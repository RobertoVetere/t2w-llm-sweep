# Portability probe: hypothetical geometry with BPFO ~ 3.95x (next to the 4x shaft line seen in healthy windows)
import numpy as np, torch, t2w_base as tb
tb.DBALL = tb.DPITCH * (1 - 3.85 / 4.5)
import iter1, iter2
print('bpfo order', round(tb.fault_orders()['bpfo'], 3))
d = np.load('cases.npz')
for i in range(1, 6):
    x = torch.tensor(d['X'][i:i+1, None]); r = float(d['rpm'][i])
    a = iter1.Net(r)(x)[0]; b = iter2.Net(r)(x)[0]
    print(i, 'iter1 OR', round(a[3].item(), 2), 'pred', a.argmax().item(), '| iter2 OR', round(b[3].item(), 2), 'pred', b.argmax().item())
