"""Checks of frames.py.

Run: PYTHONPATH=<repo root> <env python> checks_frames.py
"""
import collections
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.utv_operations as utv_operations

from uniform import UniformT3, Masks
import frames as F

t_start = time.perf_counter()
d, N, n, r, W = 4, 9, 5, 6, 40
SHAPE = (9, 7, 8, 9)
rng = np.random.default_rng(0)
ww = rng.standard_normal((d, W, N))                       # the padding of ww is junk too
b = rng.standard_normal(W)
packed = ut3.PackedVectors(ww, SHAPE)


def pattern(tucker, tt):
    m = Masks.prefix(SHAPE, tucker, tt, n, r)
    u = UniformT3(rng.standard_normal((d, n, N)) / 3, rng.standard_normal((d, r, n, r)) / 2)
    return u, m


def gappy(tucker, tt, legs):
    def spread(counts, width):
        out = np.zeros((len(counts), width), bool)
        for row, c in zip(out, counts):
            row[rng.permutation(width)[:c]] = True
        return out
    tkm, ttm = spread(tucker, n), spread(tt, r)
    ttm[0], ttm[-1] = np.arange(r) == legs[0], np.arange(r) == legs[1]
    u, _ = pattern(tucker, tt)
    return u, Masks(SHAPE, tkm, ttm)


def rank_deficient():
    """Content of ranks 2, zero-padded into masks of ranks 4."""
    u, small = pattern((2,) * 4, (1, 2, 2, 2, 1))
    u = u.masked(small)
    m = Masks.prefix(SHAPE, (4,) * 4, (1, 4, 4, 4, 1), n, r)
    off = lambda a, mask: np.where(mask, a, rng.standard_normal(a.shape))       # junk off the wider masks
    keep_tk = m.tucker_edge_mask[:, :, None] & (np.arange(N) < np.asarray(SHAPE)[:, None])[:, None, :]
    keep_tt = (m.tt_edge_mask[:-1][:, :, None, None] & m.tucker_edge_mask[:, None, :, None]
               & m.tt_edge_mask[1:][:, None, None, :])
    return UniformT3(off(u.tucker_supercore, keep_tk), off(u.tt_supercore, keep_tt)), m


PATTERNS = {
    'plain':       pattern((3, 3, 3, 3), (1, 3, 3, 3, 1)),
    'uneven':      pattern((2, 4, 3, 4), (1, 2, 5, 4, 1)),
    'rank 1':      pattern((1, 1, 1, 1), (1, 1, 1, 1, 1)),
    'max minimal': pattern((5, 5, 5, 5), (1, 5, 6, 5, 1)),
    'non-minimal': pattern((5, 2, 5, 3), (1, 2, 6, 2, 1)),
    'full':        pattern((5, 5, 5, 5), (1, 6, 6, 6, 1)),
    'rank-defic.': rank_deficient(),
    'gappy':       gappy((3, 4, 2, 3), (1, 3, 4, 3, 1), legs=(2, 4)),
}
GENERIC = ['plain', 'uneven', 'rank 1', 'max minimal', 'gappy']       # minimal ranks, full-rank content

traces = collections.Counter()


def jitted(name, f, **kwargs):
    def wrapper(*args):
        traces[name] += 1
        return f(*args)
    return jax.jit(wrapper, **kwargs)


frame_at = jitted('frame_at', F.frame_at)
tangent_chain = jitted('tangent_chain', F.tangent_chain)
retract = jitted('retract', lambda fr, c, v, fm: F.retract(fr, c, v, fm, n, r))
gradient = jitted('riemannian_gradient', F.riemannian_gradient)
inner = jitted('inner', F.inner)

table = collections.OrderedDict()
failures = []


def record(check, name, value, tol):
    table.setdefault(check, {})[name] = value
    if tol is not None and not value <= tol:
        failures.append('%s [%s]: %.2e > %.0e' % (check, name, value, tol))


def amax(*arrays):
    return max(float(np.max(np.abs(np.asarray(a)), initial=0.0)) for a in arrays)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(np.asarray(b)), 1e-300))


def dense(tk, tt, left, right):
    """Dense tensor of d Tucker and TT cores with closing vectors, cut to SHAPE."""
    out = left[None, :]                                         # (modes so far, bond)
    for B, G, Ni in zip(tk, tt, SHAPE):
        core = np.einsum('axb,xo->aob', G, B)[:, :Ni, :]
        out = np.einsum('Pa,aob->Pob', out, core).reshape((-1, core.shape[-1]))
    return (out @ right).reshape(SHAPE)


def point_dense(u, m):
    um = u.masked(m)
    return dense(np.asarray(um.tucker_supercore), np.asarray(um.tt_supercore),
                 m.left_end().astype(float), m.right_end().astype(float))


def tangent_dense(frame, coordinates, fm):
    """The tensor of a tangent, sum of the 2d terms."""
    D, U, L, R = (np.asarray(a) for a in (frame.down, frame.up, frame.left, frame.right))
    V, H = (np.asarray(a) for a in coordinates)
    left, right = np.asarray(fm.left[0]).astype(float), np.asarray(fm.right[-1]).astype(float)
    total = 0.0
    for i in range(d):
        for tk_i, tt_i in ((D[i], H[i]), (V[i], U[i])):
            total = total + dense([*D[:i], tk_i, *D[i + 1:]], [*L[:i], tt_i, *R[i + 1:]], left, right)
    return total


def host(fm):
    return tuple(np.asarray(a) for a in (fm.down, fm.up, fm.left, fm.right))


def frame_tuple(frame, fm):
    """(frame, fm) as today's backend frame tuple."""
    return (frame.down, frame.up, frame.left, frame.right, fm.shape, host(fm))


def diag_error(gram, mask):
    return amax(np.asarray(gram) - np.eye(mask.shape[-1]) * mask[..., None, :])


for name, (u, m) in PATTERNS.items():
    frame, centers, fm = frame_at(u, m)
    D, U, L, R = (np.asarray(a) for a in (frame.down, frame.up, frame.left, frame.right))
    V, H = (np.asarray(a) for a in centers)
    dm, um, lm, rm = host(fm)

    # 1. frame_at
    record('1 down orthonormal', name, diag_error(np.einsum('dxo,dyo->dxy', D, D), dm), 1e-12)
    record('1 up orthonormal', name, diag_error(np.einsum('daxb,dayb->dxy', U, U), um), 1e-12)
    record('1 left orthonormal', name, diag_error(np.einsum('daxb,daxc->dbc', L, L), lm[1:]), 1e-12)
    record('1 right orthonormal', name, diag_error(np.einsum('daxb,dcxb->dac', R, R), rm[:-1]), 1e-12)
    mf, mc = frame.masked(fm), fm.masked(centers)
    record('1 frame zero off mask (exact)', name,
           amax(D - np.asarray(mf.down), U - np.asarray(mf.up), L - np.asarray(mf.left), R - np.asarray(mf.right)), 0.0)
    record('1 centers zero off mask (exact)', name, amax(V - np.asarray(mc[0]), H - np.asarray(mc[1])), 0.0)

    data = (u.tucker_supercore, u.tt_supercore, SHAPE, (m.tucker_edge_mask, m.tt_edge_mask))
    lib_frame, lib_centers = ufv_conversions.ut3_orthogonal_representations(data)
    record('1 masks = library (count of differences)', name,
           float(sum(int(np.sum(a != c)) if a.shape == c.shape else 999 for a, c in zip(host(fm), lib_frame[5]))), 0.0)
    # entrywise is informational: basis vectors are fixed only up to sign, and completions of zero directions not at all
    record('1 frame - library, entrywise (info)', name,
           amax(*[a - np.asarray(c) for a, c in zip((D, U, L, R), lib_frame[:4])]), None)
    record('1 |frame| = |library|, entrywise', name,
           amax(*[np.abs(a) - np.abs(np.asarray(c)) for a, c in zip((D, U, L, R), lib_frame[:4])]),
           None if name == 'rank-defic.' else 1e-10)

    X = point_dense(u, m)
    legs = (lm[0].astype(float), rm[-1].astype(float))
    worst = 0.0
    for i in range(d):
        for tk_i, tt_i in ((D[i], H[i]), (V[i], U[i])):
            Y = dense([*D[:i], tk_i, *D[i + 1:]], [*L[:i], tt_i, *R[i + 1:]], *legs)
            worst = max(worst, rel(Y, X))
    record('1 all 2d representations = point', name, worst, 1e-12)

    zero = tuple(np.zeros_like(c) for c in (V, H))
    chain = tangent_chain(frame, centers, zero)
    record('1 tangent_chain at zero = point', name, rel(point_dense(chain, F._shifted_tensor_masks(fm)), X), 1e-12)

    # the tangent_chain of a tangent, against the sum of its 2d terms
    v = fm.masked(tuple(jnp.asarray(rng.standard_normal(c.shape)) for c in centers))
    v = utv_operations.utv_orthogonal_gauge_projection(frame_tuple(frame, fm), v)
    scale = 0.3 * np.linalg.norm(X) / float(jnp.sqrt(inner(v, v, fm)))
    v = tuple(scale * c for c in v)
    record('1 inner = dense norm**2', name,
           rel(float(inner(v, v, fm)), np.sum(tangent_dense(frame, v, fm) ** 2)), 1e-12)
    chain = tangent_chain(frame, centers, v)
    cm = F._shifted_tensor_masks(fm)
    record('1 tangent_chain = point + tangent', name,
           rel(point_dense(chain, cm), X + tangent_dense(frame, v, fm)), 1e-12)
    # off the masks the chain holds R[0] (left leg, second block) and L[d-1] (right leg, first block), nothing else
    tk_c, tt_c = np.asarray(chain.tucker_supercore), np.array(chain.tt_supercore)
    tt_c[0, r:] = 0
    tt_c[-1, :, :, :r] = 0
    chain_off = chain.masked(cm)
    record('5 tangent_chain off mask, beyond end blocks', name,
           amax(tk_c - np.asarray(chain_off.tucker_supercore), tt_c - np.asarray(chain_off.tt_supercore)), 0.0)

    # 2. retract against the library's utv_retract, same frame and coordinates; junk off the masks on v
    junk = tuple(c + 7.0 * jnp.asarray(rng.standard_normal(c.shape)) for c in v)
    junk = tuple(c + (j - mj) for c, j, mj in zip(v, junk, fm.masked(junk)))
    u2, m2 = retract(frame, centers, junk, fm)
    lib = utv_operations.utv_retract(frame_tuple(frame, fm), centers, v)
    lib_u, lib_m = UniformT3(lib[0], lib[1]), Masks(SHAPE, *lib[3])
    record('2 retract: dense = library', name, rel(point_dense(u2, m2), point_dense(lib_u, lib_m)), 1e-11)
    mine_tk, mine_tt = np.asarray(m2.tucker_edge_mask), np.asarray(m2.tt_edge_mask)
    same_widths = lib_m.tucker_edge_mask.shape == mine_tk.shape and lib_m.tt_edge_mask.shape == mine_tt.shape
    record('2 retract: widths = library (differ)', name, float(not same_widths), 0.0)
    record('2 retract: Tucker, interior masks = library', name,
           float(np.sum(mine_tk != lib_m.tucker_edge_mask) + np.sum(mine_tt[1:-1] != lib_m.tt_edge_mask[1:-1])), 0.0)
    record('2 retract: leg slots moved by library', name,
           float(np.sum(lib_m.tt_edge_mask[[0, -1]] != np.asarray(m.tt_edge_mask)[[0, -1]])), None)
    record('2 retract: leg slots moved by prototype', name,
           float(np.sum(mine_tt[[0, -1]] != np.asarray(m.tt_edge_mask)[[0, -1]])), 0.0)
    um2 = u2.masked(m2)
    record('5 retract zero off mask', name,
           amax(np.asarray(u2.tucker_supercore) - np.asarray(um2.tucker_supercore),
                np.asarray(u2.tt_supercore) - np.asarray(um2.tt_supercore)), 0.0)

    # 3. gradient
    g, f = gradient(frame, centers, fm, ww, b)
    gm = fm.masked(g)
    record('5 gradient zero off mask', name, amax(*[a - c for a, c in zip(g, gm)]), 0.0)
    gV, gH = (np.asarray(a) for a in g)
    record('3 gradient gauged', name,
           max(amax(np.einsum('dxo,dyo->dxy', gV, D)),
               amax(np.einsum('daxb,daxc->dbc', L[:-1], gH[:-1]))) / max(amax(gV, gH), 1.0), 1e-12)

    G = tangent_dense(frame, g, fm)
    apply_dense = lambda T: np.einsum('ijkl,wi,wj,wk,wl->w', T, *[w[:, :Ni] for w, Ni in zip(ww, SHAPE)])
    resid = apply_dense(X) - b
    record('3 objective = dense', name, rel(float(f), 0.5 * np.sum(resid ** 2)), 1e-12)
    # <grad, xi> = df(x)[xi] for tangent xi, from the dense tensors only
    record('3 <grad, v> = derivative (dense)', name,
           rel(float(inner(g, v, fm)), float(resid @ apply_dense(tangent_dense(frame, v, fm)))), 1e-10)
    record('3 |grad|: inner = dense', name, rel(float(inner(g, g, fm)), np.sum(G ** 2)), 1e-12)

    ux = ut3.UniformTuckerTensorTrain(u.tucker_supercore, u.tt_supercore, SHAPE,
                                      ut3.UT3Masks(m.tucker_edge_mask, m.tt_edge_mask))
    p = t3m.MANIFOLD.base_point(ux)
    lib_g = t3m.MANIFOLD.riesz(p.frame.apply_transpose(packed, ux.apply(packed) - b))
    LG = tangent_dense(F.UniformFrame(*p.frame.data[:4]), lib_g.coordinates,
                       F.FrameMasks(SHAPE, *p.frame.data[5]))
    tol = 1e-10 if name in GENERIC else None
    record('3 grad: dense = library', name, rel(G, LG), tol)
    record('3 grad: norm = library', name,
           rel(float(jnp.sqrt(inner(g, g, fm))), float(t3m.MANIFOLD.norm(lib_g))), tol)

    t = 1e-4 * np.linalg.norm(X) / np.linalg.norm(G)
    u3, m3 = retract(frame, centers, tuple(-t * c for c in g), fm)
    f3 = 0.5 * np.sum((apply_dense(point_dense(u3, m3)) - b) ** 2)
    record('3 descent: (f_new - f)/(t |g|^2)', name, float((f3 - float(f)) / (t * np.sum(G ** 2))), -0.5)

for name_, count in traces.items():
    if count != 1:
        failures.append('%s traced %d times' % (name_, count))

print('d=%d, N=%d, n=%d, r=%d, shape=%s, C=K=(), W=%d. Junk off the masks on input.\n' % (d, N, n, r, SHAPE, W))
for name, (u, m) in PATTERNS.items():
    print('  %-12s tucker %s  tt %s' % (name, tuple(int(x) for x in m.tucker_ranks()),
                                        tuple(int(x) for x in m.tt_ranks())))
print('\n%-44s' % 'check' + ''.join('%13s' % k for k in PATTERNS))
for check in sorted(table, key=lambda c: c[0]):
    print('%-44s' % check + ''.join('%13.1e' % table[check][k] for k in PATTERNS))
print('\n4. traces over the %d patterns: %s' % (len(PATTERNS), ', '.join('%s %d' % kv for kv in traces.items())))
print('wall time %.0f s\n' % (time.perf_counter() - t_start))
print('ALL CHECKS PASSED' if not failures else 'FAILURES:\n  ' + '\n  '.join(failures))
