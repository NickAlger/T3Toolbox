"""Repeat-call cost of the norm (down-orthogonalize, left-orthogonalize, read the last core): static masks (today's
frontend, masks compiled in) against traced masks (the prototype of e2), at growing padded sizes. One rank pattern each.

Run: PYTHONPATH=<repo root> <env python> e2b_overhead_by_size.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orth
import t3toolbox.uniform_tucker_tensor_train as ut3


def make(d, N, n, r, shape):
    prefix = lambda ranks, pad: jnp.arange(pad) < ranks[..., None]

    def apply_masks(tk, tt, tkm, ttm):
        mtk = jnp.einsum('dnN,dn,dN->dnN', tk, tkm, prefix(jnp.asarray(shape), N))
        return mtk, jnp.einsum('dlnr,dl,dn,dr->dlnr', tt, ttm[:-1], tkm, ttm[1:])

    def down(tk, tt, tkm, ttm):
        mtk, mtt = apply_masks(tk, tt, tkm, ttm)
        new_ranks = jnp.minimum(tkm.sum(axis=-1), jnp.asarray(shape))
        new_tk, new_tt = ut3_orth.down_orthogonalize_tucker_supercores(
            mtk, mtt, row_mask=prefix(jnp.asarray(shape), N), col_mask=tkm, out_mask=prefix(new_ranks, min(n, N)))
        return new_tk, new_tt, prefix(new_ranks, new_tk.shape[-2]), ttm

    def left(tk, tt, tkm, ttm, unrolled):
        mtk, mtt = apply_masks(tk, tt, tkm, ttm)
        tt_ranks, tucker_ranks = ttm.sum(axis=-1), tkm.sum(axis=-1)
        if unrolled:                                       # a Python loop over the modes, as the library's host code
            q = [tt_ranks[0]]
            for i in range(d - 1):
                q.append(jnp.minimum(q[i] * tucker_ranks[i], tt_ranks[i + 1]))
            new_ranks = jnp.stack(q + [tt_ranks[d]])
        else:                                              # a scan
            step = lambda q, x: (jnp.minimum(q * x[0], x[1]),) * 2
            _, inner = jax.lax.scan(step, tt_ranks[0], (tucker_ranks[:-1], tt_ranks[1:-1]))
            new_ranks = jnp.concatenate([tt_ranks[:1], inner, tt_ranks[-1:]])
        new_prefix = prefix(new_ranks, r)
        lm = jnp.concatenate([ttm[:1], new_prefix[1:-1]])
        rows = (lm[:-1][:, :, None] & tkm[:-1][:, None, :]).reshape(d - 1, r * n)
        new_tt = orth.tt_left_orthogonalize(mtt, pad_masks=(rows, ttm[1:-1], new_prefix[1:-1]))
        return mtk, new_tt, tkm, jnp.concatenate([ttm[:1], new_prefix[1:-1], ttm[-1:]])

    def norm(tk, tt, tkm, ttm, unrolled=False):
        tk, tt, tkm, ttm = left(*down(tk, tt, tkm, ttm), unrolled)
        return jnp.sqrt(jnp.sum(apply_masks(tk, tt, tkm, ttm)[1][-1] ** 2))
    return norm


def timed(f, *args, reps):
    t0 = time.perf_counter(); jax.block_until_ready(f(*args)); first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(reps):
        out = f(*args)
    jax.block_until_ready(out)
    return first, (time.perf_counter() - t0) / reps


print('%-28s | %21s | %21s | %21s' % ('padded (d, N, n, r)', 'static masks', 'traced, scan', 'traced, unrolled'))
print('%-28s | %10s %10s | %10s %10s | %10s %10s' % ('', 'first s', 'repeat us', 'first s', 'repeat us', 'first s', 'repeat us'))
rng = np.random.default_rng(0)
for d, N, n, r, reps in [(5, 9, 6, 7, 300), (8, 40, 12, 16, 200), (8, 100, 24, 32, 60), (8, 200, 40, 64, 15), (32, 40, 12, 16, 60)]:
    shape = (N,) * d
    tkm = np.arange(n) < np.full(d, max(n // 2, 1))[:, None]
    ttm = np.arange(r) < np.array([1] + [max(r // 2, 1)] * (d - 1) + [1])[:, None]
    tk, tt = jnp.asarray(rng.standard_normal((d, n, N))), jnp.asarray(rng.standard_normal((d, r, n, r)))
    norm = make(d, N, n, r, shape)
    x = ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(tkm, ttm))
    a = timed(jax.jit(lambda x: x.norm()), x, reps=reps)
    b = timed(jax.jit(lambda *z: norm(*z)), tk, tt, jnp.asarray(tkm), jnp.asarray(ttm), reps=reps)
    c = timed(jax.jit(lambda *z: norm(*z, unrolled=True)), tk, tt, jnp.asarray(tkm), jnp.asarray(ttm), reps=reps)
    assert abs(float(x.norm()) - float(norm(tk, tt, jnp.asarray(tkm), jnp.asarray(ttm)))) < 1e-9 * float(x.norm())
    print('%-28s | %10.2f %10.0f | %10.2f %10.0f | %10.2f %10.0f'
          % ((d, N, n, r), a[0], 1e6 * a[1], b[0], 1e6 * b[1], c[0], 1e6 * c[1]))
