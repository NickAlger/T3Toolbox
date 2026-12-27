"""Orthogonalization and the norm with TRACED masks, on the library's own kernels, unmodified.

The library's ut3_down_orthogonalize_tucker_cores / ut3_left_orthogonalize_tt_cores do their mask arithmetic on the
host with numpy. Here the same arithmetic is written with jnp (about forty lines), and the SVD kernels are the
library's (down_orthogonalize_tucker_supercores, tt_left_orthogonalize with pad_masks=), called as they are.

Checks, at one padded size and many rank patterns:
  - one trace of the jitted function covers every pattern;
  - the result agrees with the library's host-mask functions (masks, dense tensor, orthogonality, norm).

Run: PYTHONPATH=<repo root> <env python> e2_traced_orthogonalization.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orth
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.uniform_tucker_tensor_train as ut3

d, N, n, r = 5, 9, 6, 7                   # the padded sizes: fixed for the whole script
shape = (9, 7, 8, 9, 6)                   # real mode sizes (static)


# ------------------------------------------------------------------ mask arithmetic, traced (jnp)
def prefix(ranks, pad):
    return jnp.arange(pad) < ranks[..., None]


def apply_masks(tk, tt, tkm, ttm):
    shape_mask = prefix(jnp.asarray(shape), N)
    mtk = jnp.einsum('dnN,dn,dN->dnN', tk, tkm, shape_mask)
    mtt = jnp.einsum('dlnr,dl,dn,dr->dlnr', tt, ttm[:-1], tkm, ttm[1:])
    return mtk, mtt


def down_orthogonalize(tk, tt, tkm, ttm):
    mtk, mtt = apply_masks(tk, tt, tkm, ttm)
    shape_arr = jnp.asarray(shape)
    new_ranks = jnp.minimum(tkm.sum(axis=-1), shape_arr)
    new_tk, new_tt = ut3_orth.down_orthogonalize_tucker_supercores(          # the library's kernel, as it is
        mtk, mtt, row_mask=prefix(shape_arr, N), col_mask=tkm, out_mask=prefix(new_ranks, min(n, N)))
    return new_tk, new_tt, prefix(new_ranks, new_tk.shape[-2]), ttm


def left_orthogonalize(tk, tt, tkm, ttm):
    mtk, mtt = apply_masks(tk, tt, tkm, ttm)
    tt_ranks, tucker_ranks = ttm.sum(axis=-1), tkm.sum(axis=-1)

    def recurrence(q, x):                                  # q[i+1] = min(q[i] n[i], r[i+1]): a scan, no unrolling
        n_i, r_next = x
        q_next = jnp.minimum(q * n_i, r_next)
        return q_next, q_next
    _, q_inner = jax.lax.scan(recurrence, tt_ranks[0], (tucker_ranks[:-1], tt_ranks[1:-1]))
    new_ranks = jnp.concatenate([tt_ranks[:1], q_inner, tt_ranks[-1:]])

    new_prefix = prefix(new_ranks, r)
    left = jnp.concatenate([ttm[:1], new_prefix[1:-1]])    # step 0 reads the boundary leg's own mask
    rows = (left[:-1][:, :, None] & tkm[:-1][:, None, :]).reshape(d - 1, r * n)
    cols, outs = ttm[1:-1], new_prefix[1:-1]
    new_tt = orth.tt_left_orthogonalize(mtt, pad_masks=(rows, cols, outs))   # the library's sweep, as it is
    new_ttm = jnp.concatenate([ttm[:1], new_prefix[1:-1], ttm[-1:]])
    return mtk, new_tt, tkm, new_ttm


def norm(tk, tt, tkm, ttm):
    tk, tt, tkm, ttm = left_orthogonalize(*down_orthogonalize(tk, tt, tkm, ttm))
    _, mtt = apply_masks(tk, tt, tkm, ttm)
    return jnp.sqrt(jnp.sum(mtt[-1] ** 2))


traces = {'orth': 0, 'norm': 0}
def _orth(tk, tt, tkm, ttm):
    traces['orth'] += 1
    return left_orthogonalize(*down_orthogonalize(tk, tt, tkm, ttm))
def _norm(tk, tt, tkm, ttm):
    traces['norm'] += 1
    return norm(tk, tt, tkm, ttm)
orth_jit, norm_jit = jax.jit(_orth), jax.jit(_norm)

# ------------------------------------------------------------------ rank patterns at one padded size
rng = np.random.default_rng(0)
patterns = [
    ((2, 2, 2, 2, 2), (1, 2, 2, 2, 2, 1)),
    ((3, 4, 2, 5, 3), (1, 3, 4, 2, 3, 1)),
    ((6, 6, 6, 6, 6), (1, 6, 7, 7, 6, 1)),
    ((6, 1, 6, 2, 6), (1, 7, 7, 7, 7, 1)),               # not minimal: the sweep lowers ranks
    ((3, 4, 2, 5, 3), (2, 3, 4, 2, 3, 3)),               # wide boundary legs
    ((4, 4, 4, 4, 4), (1, 1, 1, 1, 1, 1)),
]
gappy = (np.array([[1, 0, 1, 1, 0, 0]] * d, bool), np.array([[1, 0, 0, 0, 0, 0, 0]] + [[0, 1, 1, 0, 1, 0, 0]] * (d - 1)
                                                            + [[0, 0, 0, 1, 0, 0, 0]], bool))

def masks_of(pattern):
    if isinstance(pattern[0], np.ndarray):
        return pattern
    tucker_ranks, tt_ranks = pattern
    return (np.arange(n) < np.array(tucker_ranks)[:, None]), (np.arange(r) < np.array(tt_ranks)[:, None])

print('%-52s %10s %10s %10s %10s' % ('ranks', 'masks eq', 'dense err', 'orth res', 'norm err'))
t_first = None
for pattern in patterns + [gappy]:
    tkm, ttm = masks_of(pattern)
    tk = rng.standard_normal((d, n, N))                    # junk everywhere: the masks say what is real
    tt = rng.standard_normal((d, r, n, r))
    data = (tk, tt, shape, (tkm, ttm))

    # the library, host masks, numpy
    lib = ut3_linalg._ut3_left_orthogonalized(data)
    lib_norm = ut3_linalg.ut3_norm(data, 'open', 'open')
    dense = ut3_conversions.ut3_to_dense(data, 'open', 'open')

    # traced masks, one compiled program
    t0 = time.perf_counter()
    new_tk, new_tt, new_tkm, new_ttm = orth_jit(jnp.asarray(tk), jnp.asarray(tt), jnp.asarray(tkm), jnp.asarray(ttm))
    nrm = norm_jit(jnp.asarray(tk), jnp.asarray(tt), jnp.asarray(tkm), jnp.asarray(ttm))
    jax.block_until_ready(nrm)
    t_first = t_first or time.perf_counter() - t0
    out = (np.asarray(new_tk), np.asarray(new_tt), shape, (np.asarray(new_tkm), np.asarray(new_ttm)))

    masks_equal = all(np.array_equal(a, b) for a, b in zip(out[3], lib[3]))
    dense_err = np.linalg.norm(ut3_conversions.ut3_to_dense(out, 'open', 'open') - dense) / np.linalg.norm(dense)
    L = out[1][:-1] * out[3][1][:-2, :, None, None] * out[3][0][:-1, None, :, None] * out[3][1][1:-1, None, None, :]
    gram = np.einsum('dany,danz->dyz', L, L)
    orth_res = max(np.abs(gram[i] - np.diag(out[3][1][i + 1].astype(float))).max() for i in range(d - 1))
    label = 'gappy masks' if isinstance(pattern[0], np.ndarray) else '%s %s' % pattern
    print('%-52s %10s %10.1e %10.1e %10.1e' % (label, masks_equal, dense_err, orth_res, abs(float(nrm) - lib_norm) / lib_norm))

print('\ntraces of the jitted functions over %d rank patterns: orthogonalize %d, norm %d'
      % (len(patterns) + 1, traces['orth'], traces['norm']))

# ------------------------------------------------------------------ the same through today's frontend
count = {'k': 0}
def frontend_norm(x):
    count['k'] += 1
    return x.norm()
fn = jax.jit(frontend_norm)
times = []
for pattern in patterns:
    tkm, ttm = masks_of(pattern)
    x = ut3.UniformTuckerTensorTrain(jnp.asarray(rng.standard_normal((d, n, N))), jnp.asarray(rng.standard_normal((d, r, n, r))),
                                     shape, ut3.UT3Masks(tkm, ttm))
    t0 = time.perf_counter(); jax.block_until_ready(fn(x)); times.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); jax.block_until_ready(fn(x)); warm = time.perf_counter() - t0
print('today, jit(lambda x: x.norm()) over %d rank patterns: %d traces; first call of each pattern %.2f to %.2f s, a '
      'repeat call %.4f s' % (len(patterns), count['k'], min(times), max(times), warm))
t0 = time.perf_counter()
for pattern in patterns:
    tkm, ttm = masks_of(pattern)
    jax.block_until_ready(norm_jit(jnp.asarray(tk), jnp.asarray(tt), jnp.asarray(tkm), jnp.asarray(ttm)))
print('traced masks: first call (both programs) %.2f s; then %.4f s a call at any rank pattern'
      % (t_first, (time.perf_counter() - t0) / len(patterns)))

# ------------------------------------------------------------------ a fair repeat-call timing: arrays already on the device
def timed(f, *args, reps=200):
    jax.block_until_ready(f(*args))
    t0 = time.perf_counter()
    for _ in range(reps):
        out = f(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / reps

tkm, ttm = masks_of(patterns[1])
tk_j, tt_j = jnp.asarray(rng.standard_normal((d, n, N))), jnp.asarray(rng.standard_normal((d, r, n, r)))
x_static = ut3.UniformTuckerTensorTrain(tk_j, tt_j, shape, ut3.UT3Masks(tkm, ttm))
t_static = timed(fn, x_static)
t_traced = timed(norm_jit, tk_j, tt_j, jnp.asarray(tkm), jnp.asarray(ttm))
print('repeat call of the norm, same padded sizes, arrays on the device: static masks %.0f us, traced masks %.0f us'
      % (1e6 * t_static, 1e6 * t_traced))
