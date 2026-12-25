"""Scout script (read-only): jet slots contracted by one full x full product term, over_orders='loop' vs 'scan'."""
import numpy as np
import t3toolbox.backend.base.contractions as c
orig = c.contract
rec = []
def spy(subs, *ops, **kw):
    rec.append((subs, [op.shape for op in ops]))
    return orig(subs, *ops, **kw)
c.contract = spy
for n in (2, 4, 8):
    lens = c.GroupLengths(P=1, W=1, K=0, C=0)
    mu, nu, G = np.ones((n + 1, 5, 3)), np.ones((n + 1, 5, 4)), np.ones((3, 2, 4))
    out = {}
    for form in ('loop', 'scan'):
        rec.clear()
        c.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu, G, nu, lens=lens, order=(n,), over_orders=form)
        out[form] = (len(rec), sum(s[0][0] for _, s in rec), rec[0][0])
    print('order (%d,): loop: %d contract calls, %d carrier slots in all (string %s); scan: %d calls, %d slots; (n+1)(n+2)/2=%d, (n+1)^2=%d'
          % (n, out['loop'][0], out['loop'][1], out['loop'][2], out['scan'][0], out['scan'][1], (n + 1) * (n + 2) // 2, (n + 1) ** 2))
