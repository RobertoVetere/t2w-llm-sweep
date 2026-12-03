"""Per-band breakdown of the IR/B/OR scores (for the reasoning doc)."""
import numpy as np, torch
import iter1, t2w_base as T

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']

net1730, net1750 = iter1.Net(1730), iter1.Net(1750)

def band_scores(net, x):
    net.eval()
    xt = torch.tensor(x, dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        y1 = torch.relu(net.fb(xt))
        e = net.pool(net.absum(y1))
        z = torch.relu(net.fourier(e))
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, T.NPH, T.NPH).view(B, K, net.F)
        zs = net.norm(m)
        g = net.gather(zs).view(B * K, 1, -1)
        g = net.slotmax(g).view(B, K, net.nh)
        sc = net.harm(g)
        out, _ = net.forward(xt, return_scores=True)
    return sc[0].numpy(), zs[0].numpy(), out.numpy()[0]

for i in range(len(X)):
    r = int(rpm[i])
    net = net1730 if r == 1730 else net1750
    sc, zs, out = band_scores(net, X[i])
    fr = r / 60.0
    o = T.fault_orders()
    frq = {'bpfi': o['bpfi'] * fr, 'bsf': o['bsf'] * fr, 'fr': fr, '2fr': 2 * fr,
           '2bsf': 2 * o['bsf'] * fr, '4bsf': 4 * o['bsf'] * fr,
           'bpfo': o['bpfo'] * fr, '2bpfo': 2 * o['bpfo'] * fr}
    cols = {k: int(np.argmin(np.abs(T.FGRID - v))) for k, v in frq.items()}
    print('win %d rpm=%d true=%d  sc per band (IR,B,OR):' % (i, r, y[i]))
    for k in range(len(T.BANDS)):
        lo, hi = T.BANDS[k]
        zline = '  '.join('%s:%+.1f' % (kk, zs[k, cols[kk]]) for kk in
                          ['bpfi', 'fr', '2fr', 'bsf', '2bsf', '4bsf', 'bpfo', '2bpfo'])
        print('  %6d-%-6d  IR=%5.2f B=%5.2f OR=%5.2f | %s'
              % (lo, hi, sc[k, 0], sc[k, 1], sc[k, 2], zline))

# batched forward check (B=3, same rpm)
x = (np.random.default_rng(1).standard_normal((3, 1, T.WIN)) * 1e-3).astype(np.float32)
with torch.no_grad():
    o3 = net1730(torch.tensor(x))
print('batched (3,1,24000) ->', o3.shape, o3.numpy().round(2))
