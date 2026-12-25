"""What one engine call costs beyond its contractions, and whether the one-site product runs inside one jitted CG loop."""
import time, numpy as np, jax, jax.numpy as jnp
import one_core as oc
jax.config.update('jax_enable_x64', True)
rng = np.random.default_rng(0)
def best(fn, n=30):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); jax.block_until_ready(fn()); ts.append(time.perf_counter() - t)
    return 1e3 * np.median(ts)
def bare(P, mu, xi, nu, xnp=np):
    e = xnp.einsum('wip,wi->wp', xnp.einsum('wa,aib->wib', mu, P), xi); c = xnp.sum(e * nu, 1)
    T = (mu * c[:, None])[:, :, None] * xi[:, None, :]
    return xnp.einsum('wai,wb->aib', T, nu)
print('ms per product by J\'MJ for one TT core, n = r = 10 (median of 30; a shared laptop CPU, one BLAS thread: indicative only)')
print('%8s %12s %12s %14s %14s' % ('samples', 'numpy bare', 'numpy engine', 'jax bare, jit', 'jax engine, jit'))
for W in (10, 300, 3000):
    a = [rng.standard_normal(s) for s in ((10, 10, 10), (W, 10), (W, 10), (W, 10))]; j = [jnp.asarray(x) for x in a]
    fb, fe = jax.jit(lambda *a: bare(*a, xnp=jnp)), jax.jit(lambda P, mu, xi, nu: oc.tt_operator(P, mu, xi, nu)[1])
    assert np.allclose(bare(*a), oc.tt_operator(*a)[1]) and np.allclose(fe(*j), bare(*a)); fb(*j)
    print('%8d %12.3f %12.3f %14.3f %14.3f' % (W, best(lambda: bare(*a)), best(lambda: oc.tt_operator(*a)[1]), best(lambda: fb(*j)), best(lambda: fe(*j))))
def cg(b, mu, xi, nu, its):
    A = lambda p: oc.tt_operator(p, mu, xi, nu)[1]
    def body(s):
        x, r, p, rr, k = s; Ap = A(p); al = rr / jnp.sum(p * Ap); r = r - al * Ap; new = jnp.sum(r * r)
        return x + al * p, r, r + new / rr * p, new, k + 1
    return jax.lax.while_loop(lambda s: s[4] < its, body, (0 * b, b, b, jnp.sum(b * b), 0))[0]
solve = jax.jit(cg); true = rng.standard_normal((10, 10, 10)); b = jnp.asarray(bare(true, *a[1:]))
t = time.perf_counter(); x = solve(b, *j[1:], 40).block_until_ready(); first = time.perf_counter() - t
print('jitted CG, 3000 samples: first call (compiles) %.2f s, later %.1f ms for 10 steps; error after 40 steps %.0e' % (first, best(lambda: solve(b, *j[1:], 10), 10), np.linalg.norm(x - true) / np.linalg.norm(true)))
