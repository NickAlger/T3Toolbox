"""Scout 02: on numpy, which kernel each `contract` call reaches, and the operand shapes of the steps of a jet
product under 'loop' and 'scan'. Tiny sizes; counts and shapes only, no timings. Runs in both envs."""
import collections
import numpy as np
try:
    import numpy._core.einsumfunc as ef          # numpy 2.x
except ImportError:
    import numpy.core.einsumfunc as ef           # numpy 1.x
import t3toolbox.backend.base.contractions as ct
from t3toolbox.backend.base.contractions import contract, jet_contract, GroupLengths

print('numpy', np.__version__)
hits = collections.Counter()
log = []
def wrap(name):
    real = getattr(ef, name, None)
    if real is None:
        return
    def spy(*args, **kw):
        hits[name] += 1
        if args and isinstance(args[0], str):
            log.append((name, args[0]))
        return real(*args, **kw)
    setattr(ef, name, spy)
for name in ('c_einsum', 'bmm_einsum', 'tensordot', 'matmul'):
    wrap(name)

rng = np.random.default_rng(0)
A = rng.standard_normal
def run(label, string, *shapes):
    hits.clear(); log.clear()
    contract(string, *[A(s) for s in shapes])
    print(f'  {label:44} {string:28} kernels={dict(hits)}  pair strings={[s for _, s in log]}')

print('(1) kernels reached by one contract call')
run('2 operands, W batch kept',        'Cio,WCo->WCi',        (4, 3), (7, 3))
run('2 operands, plain matrix product','Cab,Cbc->Cac',        (4, 3), (3, 5))
run('3 operands, no jets (W shared)',  'WCa,Caib,WCi->WCb',   (7, 3), (3, 4, 5), (7, 4))
run('3 operands, with a C stack',      'WCa,Caib,WCi->WCb',   (7, 2, 3), (2, 3, 4, 5), (7, 2, 4))
run('3 operands, product step',        'PWCa,Caib,WCi->PWCb', (5, 7, 3), (3, 4, 5), (7, 4))

print('(2) the steps of a product of two full jets, order 4: the carried operand\'s shape at each contract call')
lens = GroupLengths(P=1, W=1, K=0, C=0)
p = 4
mu, G, nu = A((p + 1, 7, 3)), A((3, 4, 5)), A((p + 1, 7, 5))
real = ct.contract
for form in ('loop', 'scan'):
    seen = []
    def spy(s, *ops, **kw):
        seen.append((s, [o.shape for o in ops]))
        return real(s, *ops, **kw)
    ct.contract = spy
    jet_contract('PWCa,Caib,PWCb->PWCi', mu, G, nu, lens=lens, order=(p,), over_orders=form)
    ct.contract = real
    slots = [shapes[0][0] for _, shapes in seen]
    print(f'  {form}: {len(seen)} contract calls, string {seen[0][0]!r}; carried-jet slots per call {slots}; '
          f'slot-contractions in all {sum(slots)}')
print('(3) the path numpy is handed for that step:', ct._pairwise_path('PWCa,Caib,WCb->PWCi'))
