"""jax.custom_jvp with a traced boolean mask as an ordinary argument (ut3_norm / ut3_inner build their rule as a closure
over the masks today)."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

@jax.custom_jvp
def masked_norm(x, mask):
    return jnp.sqrt(jnp.sum((x * mask) ** 2))

@masked_norm.defjvp
def _rule(primals, tangents):
    x, mask = primals
    dx, dmask = tangents                       # dmask: a float0 zero, ignored
    val = masked_norm(x, mask)
    return val, jnp.sum(x * mask * dx) / val

x = jnp.asarray(np.random.default_rng(0).standard_normal(6))
m3, m5 = jnp.arange(6) < 3, jnp.arange(6) < 5
count = []
def f(x, mask):
    count.append(1)
    return masked_norm(x, mask)
g = jax.jit(jax.grad(f))
print('grad, rank 3:', np.round(np.asarray(g(x, m3)), 3))
print('grad, rank 5:', np.round(np.asarray(g(x, m5)), 3))
print('exact       :', np.round(np.asarray(x * m5 / jnp.linalg.norm(x * m5)), 3))
print('traces:', len(count))
print('vmap over masks:', jax.vmap(jax.grad(masked_norm), in_axes=(None, 0))(x, jnp.stack([m3, m5])).shape)
print('hvp:', jax.jvp(jax.grad(masked_norm), (x, m5), (x, np.zeros(6, jax.dtypes.float0)))[1].shape)
