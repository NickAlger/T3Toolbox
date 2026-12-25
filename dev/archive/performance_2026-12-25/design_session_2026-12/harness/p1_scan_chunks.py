"""Prototype P1: chunk an engine call by a scan over a sample axis, with the engine unchanged.

Structural facts only (no timings): agreement with the unchunked call, the size of the traced program, and XLA's
own count of the scratch memory of the compiled program (memory_analysis, read without running it).

Two places for the scanned axis are compared:
  interior: the chunk axis is an axis of W, inside the jet axes   leaf shape  F_in + (A, B) + (N,)
  leading:  the chunk axis is put first, over whole batches        leaf shape  (A,) + F_in + (B,) + (N,)
"""
import sys
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import lax
import t3toolbox.backend.sampling.sampling_variables as sv

rng = np.random.default_rng(0)
d = 5
N = (24, 20, 28, 22, 26)
nD = (6, 5, 7, 6, 5)
nU = (6, 5, 7, 6, 5)
rL = (1, 8, 10, 9, 8, 1)
rR = (1, 8, 10, 9, 8, 1)
order, F_in = (2,), (2,)
F = (3,)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 4096

r = lambda *s: jnp.asarray(rng.standard_normal(s))
D = [r(nD[i], N[i]) for i in range(d)]
U = [r(rL[i], nU[i], rR[i + 1]) for i in range(d)]
L = [r(rL[i], nD[i], rL[i + 1]) for i in range(d)]
R = [r(rR[i], nD[i], rR[i + 1]) for i in range(d)]
frame = (D, U, L, R)
cen = ([r(nU[i], N[i]) for i in range(d)], [r(rL[i], nD[i], rR[i + 1]) for i in range(d)])
ww = [r(*F_in, M, N[i]) / np.sqrt(N[i]) for i in range(d)]
y = r(*F, M)
WANT = ('f', 'g')


def kernel(frame, cen, ww, y):                      # the engine as it is, on one batch
    return sv.sampling_variables('apply', frame, ww, WANT, order=order, y=y, centers=cen)


def add(a, b):
    return jax.tree_util.tree_map(lambda u, v: u + v, a, b)


def zeros_like_out(frame, cen, ww, y):
    out = jax.eval_shape(kernel, frame, cen, ww, y)
    return jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), out)


def chunked_interior(frame, cen, ww, y):            # ww[i]: F_in + (A, B) + (N,);  y: F + (A, B)
    A = y.shape[len(F)]
    take = lambda x, i, axis: lax.dynamic_index_in_dim(x, i, axis=axis, keepdims=False)
    one = lambda i: ([take(w, i, len(F_in)) for w in ww], take(y, i, len(F)))
    init = zeros_like_out(frame, cen, *one(0))
    def body(acc, i):
        return add(acc, kernel(frame, cen, *one(i))), None
    return lax.scan(body, init, jnp.arange(A))[0]


def chunked_leading(frame, cen, ww, y):             # ww[i]: (A,) + F_in + (B,) + (N,);  y: (A,) + F + (B,)
    init = zeros_like_out(frame, cen, [w[0] for w in ww], y[0])
    def body(acc, x):
        return add(acc, kernel(frame, cen, *x)), None
    return lax.scan(body, init, (ww, y))[0]


def n_eqns(jaxpr):
    n = 0
    for eqn in jaxpr.eqns:
        n += 1
        for sub in jax.core.jaxprs_in_params(eqn.params):
            n += n_eqns(sub)
    return n


def report(name, fn, args, reference=None):
    jitted = jax.jit(fn)
    compiled = jitted.lower(*args).compile()
    mem = compiled.memory_analysis()
    eqns = n_eqns(jax.make_jaxpr(fn)(*args).jaxpr)
    out = jitted(*args)
    flat = jnp.concatenate([jnp.ravel(a) for a in jax.tree_util.tree_leaves(out)])
    err = '' if reference is None else '  rel.err %.1e' % float(jnp.max(jnp.abs(flat - reference)) / jnp.max(jnp.abs(reference)))
    print('%-28s eqns %5d   scratch %9.2f MB   arguments %8.2f MB%s'
          % (name, eqns, mem.temp_size_in_bytes / 2**20, mem.argument_size_in_bytes / 2**20, err), flush=True)
    return flat


print('apply kind, order %s, d=%d, M=%d samples, float64; TT ranks %s, Tucker ranks %s' % (order, d, M, rL, nD))
ref = report('all at once', kernel, (frame, cen, ww, y))
for B in (M // 2, M // 4, M // 16, M // 64):
    A = M // B
    ww_int = [w.reshape(F_in + (A, B) + w.shape[-1:]) for w in ww]
    y_int = y.reshape(F + (A, B))
    report('interior  %3d x %5d' % (A, B), chunked_interior, (frame, cen, ww_int, y_int), ref)
    ww_lead = [jnp.moveaxis(w, len(F_in), 0) for w in ww_int]
    y_lead = jnp.moveaxis(y_int, len(F), 0)
    report('leading   %3d x %5d' % (A, B), chunked_leading, (frame, cen, ww_lead, y_lead), ref)

# does an eager reshape of a device array copy?
x = jnp.zeros((1024, 1024))
x2 = x.reshape(4, 256, 1024)
print('eager reshape shares the buffer:', x.unsafe_buffer_pointer() == x2.unsafe_buffer_pointer())
