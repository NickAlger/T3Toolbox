import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
exec(open('sketch_test.py').read().split("import t3toolbox.backend.algebra.ut3_orthogonalization as uo")[0])
deg = point((5, 6, 7, 4), (2, 3, 2, 2), (1, 2, 2, 2, 1), (3, 4, 3, 3), (1, 3, 3, 3, 1), 6, 5, 0)
tk, tt, s, m = deg
f = jax.jit(lambda a, b: ut3svd_sketch((a, b, s, m), max_tucker_ranks=2)[0][:2])
g = jax.jit(lambda a, b: usvd.ut3svd((a, b, s, m), max_tucker_ranks=2)[0][:2])
A = f(jnp.asarray(tk), jnp.asarray(tt)); Bb = g(jnp.asarray(tk), jnp.asarray(tt))
print('jit sketch vs jit ut3svd, max diff:', max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(A, Bb)))
