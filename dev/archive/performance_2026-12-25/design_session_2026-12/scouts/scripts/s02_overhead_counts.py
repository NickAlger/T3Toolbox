"""Scout 02: Python-level work of a WARM eager `contract` call, as function-call COUNTS (cProfile ncalls; no timings).
Tiny arrays. Where the calls go: contract's own layer vs the backend's einsum front end."""
import cProfile, pstats, collections
import numpy as np
import jax, jax.numpy as jnp
import t3toolbox.backend.base.contractions as ct
from t3toolbox.backend.base.contractions import contract

def calls(fn):
    pr = cProfile.Profile(); pr.enable(); fn(); pr.disable()
    st = pstats.Stats(pr)
    by = collections.Counter()
    for (file, line, name), (cc, nc, tt, ct_, callers) in st.stats.items():
        key = ('contractions.py' if 'contractions.py' in file else 'common.py' if 'backend/base/common' in file
               else 'numpy einsumfunc' if 'einsumfunc' in file else 'opt_einsum' if 'opt_einsum' in file
               else 'jax' if '/jax/' in file else 'other/builtin')
        by[key] += nc
    return sum(by.values()), dict(by)

m, G, x = np.ones((7, 3)), np.ones((3, 4, 5)), np.ones((7, 4))
A, y = np.ones((4, 3)), np.ones((7, 3))
for label, fn in (('numpy 3 operands', lambda: contract('WCa,Caib,WCi->WCb', m, G, x)),
                  ('numpy 2 operands', lambda: contract('Cio,WCo->WCi', A, y))):
    fn(); fn()
    print(f'{label:22} warm call: python calls {calls(fn)}')
print('cache state:', ct._checked_subscripts.cache_info(), ct._expanded_subscripts.cache_info(), ct._pairwise_path.cache_info())
mj, Gj, xj = jnp.asarray(m), jnp.asarray(G), jnp.asarray(x)
fn = lambda: contract('WCa,Caib,WCi->WCb', mj, Gj, xj)
fn(); fn()
print(f'{"jax eager 3 operands":22} warm call: python calls {calls(fn)}')
jitted = jax.jit(fn); jitted(); jitted()
print(f'{"inside jit, compiled":22} warm call: python calls {calls(jitted)}')
