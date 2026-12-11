import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.t3_operations as t3o
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.t3_linalg as t3l
import t3toolbox.backend.algebra.ut3_conversions as uc
import t3toolbox.backend.algebra.ut3_linalg as ul
np.random.seed(0)
shape = (5, 6, 7)
x = t3k.t3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
B = t3o.tucker_change_core_shapes(x[0], shape, (3, 4, 3)); G = tto.tt_change_core_shapes(x[1], (3, 4, 3), (1, 3, 3, 1))
Bj = tuple(jnp.asarray(b) for b in B); Gj = tuple(jnp.asarray(g) for g in G)
gr = jax.grad(lambda b, g: t3l.t3_norm((b, g)), argnums=(0, 1))(Bj, Gj)
print('ragged t3_norm grad finite at a degenerate point:', all(bool(jnp.all(jnp.isfinite(a))) for t in gr for a in t))
gr0 = jax.grad(lambda b, g: t3l.t3_norm((b, g)), argnums=(0, 1))(tuple(jnp.asarray(b) for b in x[0]), tuple(jnp.asarray(g) for g in x[1]))
print('ragged t3_norm grad finite at a full-rank point:  ', all(bool(jnp.all(jnp.isfinite(a))) for t in gr0 for a in t))
u = uc.t3_to_ut3((B, G))
tk, tt, s, m = u
gu = jax.grad(lambda a, b: ul.ut3_norm((a, b, s, m)), argnums=(0, 1))(jnp.asarray(tk), jnp.asarray(tt))
print('uniform ut3_norm grad finite at the same point:   ', all(bool(jnp.all(jnp.isfinite(a))) for a in gu))
