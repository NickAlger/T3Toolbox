"""Prototype P3: the first-pair and carried-jet hooks give the same numbers under every rule (numpy and jax)."""
import sys, numpy as np
sys.path.insert(0, '../bench')
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import t3toolbox.backend.base.contractions as C
import rules

rng = np.random.default_rng(0)
W, a, n, b, K = 50, 7, 4, 6, 3
cases = {
    'sweep order ()':   ('PWCa,Caib,P~WCi->PWCb', (), lambda: (rng.standard_normal((W, a)), rng.standard_normal((a, n, b)), rng.standard_normal((W, n))), dict(P=0, W=1, K=0, C=0)),
    'sweep order (3,)': ('PWCa,Caib,P~WCi->PWCb', (3,), lambda: (rng.standard_normal((4, W, a)), rng.standard_normal((a, n, b)), rng.standard_normal((2, W, n))), dict(P=1, W=1, K=0, C=0)),
    'trunk K order (3,)': ('PWCa,Caib,PWKCb->PWKCi', (3,), lambda: (rng.standard_normal((4, W, a)), rng.standard_normal((a, n, b)), rng.standard_normal((4, W, K, b))), dict(P=1, W=1, K=1, C=0)),
    'readout order (3,)': ('PWKCa,P~WCi,PWCb->KCaib', (3,), lambda: (rng.standard_normal((4, W, K, a)), rng.standard_normal((2, W, n)), rng.standard_normal((4, W, b))), dict(P=1, W=1, K=1, C=0)),
}
for name, (string, order, make, lens) in cases.items():
    ops = make(); lens = C.GroupLengths(**lens)
    for xp, tag in ((np, 'numpy'), (jnp, 'jax')):
        arrs = tuple(xp.asarray(o) for o in ops)
        ref = None
        for form in ('loop', 'scan'):
            for carrier in ('default', 'most_axes'):
                for rule in ('default',) + tuple(rules.FIRST_PAIR_RULES):
                    C._jet_roles.cache_clear()
                    rules.set_hooks(first_pair=rule, carrier=carrier, form=None)
                    C.PROTO_LOG.clear()
                    out = np.asarray(C.jet_contract(string, *arrs, lens=lens, order=order, over_orders=form))
                    ref = out if ref is None else ref
                    err = np.max(np.abs(out - ref)) / np.max(np.abs(ref))
                    assert err < 1e-12, (name, tag, form, carrier, rule, err)
        pairs = sorted({(s, p) for s, _, p in C.PROTO_LOG})
        print('%-20s %-5s ok; last variant took' % (name, tag), pairs)
