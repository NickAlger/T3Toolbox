"""How do I compute grouped and jetted contractions?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/contractions.html
(source: docs/howdoi/contractions.md). GENERATED from that page; edit the page, not this file.
"""

# --- Under jax: scan or loop ---

import jax
import jax.numpy as jnp
import numpy as np
from t3toolbox.backend.contractions import GroupLengths, jet_contract

np.random.seed(0)
lens = GroupLengths(P=1, W=1, K=0, C=0)
G = jnp.asarray(np.random.randn(3, 4, 3))  # a TT core: axes a, i, b


def step(mu, xi, form):
    order = (mu.shape[0] - 1,)
    return jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=order, over_orders=form)


def program_size(n, form):
    mu, xi = jnp.ones((n + 1, 5, 3)), jnp.ones((n + 1, 5, 4))
    return len(jax.make_jaxpr(lambda mu, xi: step(mu, xi, form))(mu, xi).jaxpr.eqns)


print('scan: same size at orders 3 and 8:', program_size(3, 'scan') == program_size(8, 'scan'))
print('loop: same size at orders 3 and 8:', program_size(3, 'loop') == program_size(8, 'loop'))

mu, xi = jnp.asarray(np.random.randn(4, 5, 3)), jnp.asarray(np.random.randn(4, 5, 4))
scanned = jax.jit(lambda mu, xi: step(mu, xi, 'scan'))(mu, xi)
looped = jax.jit(lambda mu, xi: step(mu, xi, 'loop'))(mu, xi)
print(np.allclose(scanned, looped, atol=1e-5))  # jax computes in float32 by default
