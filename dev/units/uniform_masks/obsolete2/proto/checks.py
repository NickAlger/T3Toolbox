"""Checks of the prototype against today's library with host masks. Stack shape C = () only.

Run: PYTHONPATH=<repo root> <env python> checks.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.ut3_orthogonalization as lib_orth
import t3toolbox.backend.algebra.ut3_svd as lib_svd

import functions as F
from uniform import UniformT3, Masks

T0 = time.perf_counter()
d, N, n, r, W = 5, 9, 6, 7, 4
SHAPE = (9, 7, 8, 9, 6)
TOL = 1e-10
rng = np.random.default_rng(0)

gappy_tk = np.array([[1, 0, 1, 1, 0, 0]] * d, bool)
gappy_tt = np.array([[0, 1, 0, 0, 0, 0, 1]] + [[0, 1, 1, 0, 1, 0, 0]] * (d - 1) + [[0, 0, 0, 1, 0, 0, 0]], bool)
PATTERNS = {
    'plain':       Masks.prefix(SHAPE, (2,) * 5, (1, 2, 2, 2, 2, 1), n, r),
    'uneven':      Masks.prefix(SHAPE, (3, 4, 2, 5, 3), (1, 3, 4, 2, 3, 1), n, r),
    'full':        Masks.prefix(SHAPE, (6,) * 5, (1, 6, 7, 7, 6, 1), n, r),
    'non-minimal': Masks.prefix(SHAPE, (6, 1, 6, 2, 6), (1, 7, 7, 7, 7, 1), n, r),
    'wide legs':   Masks.prefix(SHAPE, (3, 4, 2, 5, 3), (2, 3, 4, 2, 3, 3), n, r),
    'rank 1':      Masks.prefix(SHAPE, (1,) * 5, (1,) * 6, n, r),
    'gappy':       Masks(SHAPE, gappy_tk, gappy_tt),
    'bare/full':   Masks.full(d, N, n, r),                       # shape (N,)*d: a different static shape
}
SAME_SHAPE = [k for k, m in PATTERNS.items() if m.shape == SHAPE]
CAPS = (np.array([2, 3, 2, 3, 2]), np.array([1, 2, 3, 3, 2, 1]))


def junk():
    return UniformT3(rng.standard_normal((d, n, N)), rng.standard_normal((d, r, n, r)))


US = {k: junk() for k in PATTERNS}
VS = {k: junk() for k in PATTERNS}
ww = rng.standard_normal((d, W, N))                              # junk beyond the mode sizes too
av, bv = rng.standard_normal(r), rng.standard_normal(r)

failures, table = [], {}


def record(pattern, check, value, tol=TOL):
    """Keep the worst value of each check of each pattern."""
    value = float(value)
    table.setdefault(check, {})[pattern] = max(value, table.get(check, {}).get(pattern, 0.0))
    if not value <= tol:
        failures.append('%s / %s: %.2e' % (check, pattern, value))


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def neq(a, b):
    return 0.0 if np.array_equal(np.asarray(a), np.asarray(b)) else 1.0


def lib_object(u, m):
    return ut3.UniformTuckerTensorTrain(u.tucker_supercore, u.tt_supercore, m.shape,
                                        ut3.UT3Masks(np.asarray(m.tucker_edge_mask), np.asarray(m.tt_edge_mask)))


def lib_dense(data, legs):
    """Today's dense tensor of a .data tuple."""
    return ut3.UniformTuckerTensorTrain(data[0], data[1], data[2], ut3.UT3Masks(*data[3])).to_dense(legs, legs)


def marked_open(u, m):
    """Ours, legs open, cut to the marked slots of the legs."""
    T = np.asarray(F.to_dense(u, m, 'open', 'open'))
    L, R = np.asarray(m.left_end()), np.asarray(m.right_end())
    return T[L][..., R]


def off_mask(u, m):
    um = u.masked(m)
    return max(np.abs(np.asarray(u.tucker_supercore - um.tucker_supercore)).max(),
               np.abs(np.asarray(u.tt_supercore - um.tt_supercore)).max())


def orthogonality(u, m, kind):
    """Largest |Gram - diag(mask)| of the orthonormalized side."""
    tk, tt = np.asarray(u.tucker_supercore), np.asarray(u.tt_supercore)
    tkm, ttm = np.asarray(m.tucker_edge_mask), np.asarray(m.tt_edge_mask)
    if kind == 'down':
        pairs = [(np.einsum('xo,yo->xy', tk[i], tk[i]), tkm[i]) for i in range(d)]
    elif kind == 'up':
        pairs = [(np.einsum('axb,ayb->xy', tt[i], tt[i]), tkm[i]) for i in range(d)]
    elif kind == 'left':
        pairs = [(np.einsum('axb,axc->bc', tt[i], tt[i]), ttm[i + 1]) for i in range(d - 1)]
    else:
        pairs = [(np.einsum('axb,cxb->ac', tt[i], tt[i]), ttm[i]) for i in range(1, d)]
    return max(np.abs(G - np.diag(mask.astype(float))).max() for G, mask in pairs)


# ------------------------------------------------------------------ 1. chain functions after masked
for k, m in PATTERNS.items():
    u, v = US[k], VS[k]
    x, y = lib_object(u, m), lib_object(v, m)
    um, vm = u.masked(m), v.masked(m)
    record(k, '1 norm', rel(um.norm(), x.norm()))
    record(k, '1 inner', rel(um.inner(vm), x.inner(y)))
    packed = ut3.PackedVectors.pack([ww[i, :, :m.shape[i]] for i in range(d)], N=N)
    record(k, '1 apply', rel(um.apply(ww), x.apply(packed)))
    box = np.asarray(um.to_dense())
    corner = tuple(slice(0, s) for s in m.shape)
    record(k, '1 to_dense', rel(box[corner], x.to_dense()))
    outside = box.copy()
    outside[corner] = 0
    record(k, '1 to_dense outside shape is 0', np.abs(outside).max(), 0.0)
    record(k, '1 direct_sum', rel(um.direct_sum(vm).to_dense(), um.to_dense() + vm.to_dense()))
    record(k, '1 scale, neg', rel((-(2.5 * um)).to_dense(), -2.5 * um.to_dense()))
    record(k, '1 reverse', rel(um.reverse().to_dense(), um.to_dense().transpose(range(d - 1, -1, -1))))

# ------------------------------------------------------------------ jitted functions of functions.py
traces = {}


def counted(name, f):
    def g(*args):
        traces.setdefault(name, []).append(args[1].shape if isinstance(args[1], Masks) else None)
        return f(*args)
    return jax.jit(g)


FUNCS = {
    'to_dense ones':   lambda u, m: F.to_dense(u, m),
    'to_dense open':   lambda u, m: F.to_dense(u, m, 'open', 'open'),
    'to_dense vector': lambda u, m, a, b: F.to_dense(u, m, a, b),
    'down':            F.down_orthogonalize,
    'up':              F.up_orthogonalize,
    'left':            F.left_orthogonalize,
    'right':           F.right_orthogonalize,
    't3svd':           F.t3svd,
}
J = {name: counted(name, f) for name, f in FUNCS.items()}
LIB_ORTH = {'down': lib_orth.ut3_down_orthogonalize_tucker_cores, 'up': lib_orth.ut3_up_orthogonalize_tt_cores,
            'left': lib_orth.ut3_left_orthogonalize_tt_cores, 'right': lib_orth.ut3_right_orthogonalize_tt_cores}

# ------------------------------------------------------------------ 2 and 3
for idx, (k, m) in enumerate(PATTERNS.items()):
    u = US[k]
    x = lib_object(u, m)
    L, R = np.asarray(m.left_end()), np.asarray(m.right_end())

    record(k, '2 to_dense ones', rel(J['to_dense ones'](u, m), x.to_dense()))
    T = np.asarray(J['to_dense open'](u, m))
    record(k, '2 to_dense open', rel(T[L][..., R], x.to_dense('open', 'open')))
    T2 = T.copy()
    T2[np.ix_(L, *[range(s) for s in m.shape], R)] = 0
    record(k, '3 to_dense open zero off legs', np.abs(T2).max(), 0.0)
    record(k, '2 to_dense vector', rel(J['to_dense vector'](u, m, av, bv), x.to_dense(av[L], bv[R])))

    lib_left_right = {}
    for name in ('down', 'up', 'left', 'right'):
        out, mout = J[name](u, m)
        lib = LIB_ORTH[name](x.data)
        lt_k, lt_t = lib[3]
        record(k, '2 %s: masks equal library' % name,
               neq(mout.tucker_edge_mask, lt_k) + neq(mout.tt_edge_mask, lt_t), 0.0)
        record(k, '2 %s: tensor' % name, rel(marked_open(out, mout), lib_dense(lib, 'open')))
        record(k, '2 %s: orthogonality' % name, orthogonality(out, mout, name))
        record(k, '3 %s zero off mask' % name, off_mask(out, mout), 0.0)
        eager, meager = FUNCS[name](u, m)                                   # numpy masks, no jit
        record(k, '2 eager = jit', rel(marked_open(eager, meager), marked_open(out, mout)))

    # t3svd: cut to the library's widths
    out, mout, ss_n, ss_r = J['t3svd'](u, m, *CAPS)
    lib, lss_n, lss_r = lib_svd.ut3svd(x.data, max_tucker_ranks=tuple(int(c) for c in CAPS[0]),
                                       max_tt_ranks=tuple(int(c) for c in CAPS[1]))
    n2, r2 = lib[0].shape[-2], lib[1].shape[-1]
    tkm2, ttm2 = np.asarray(mout.tucker_edge_mask), np.asarray(mout.tt_edge_mask)
    record(k, '2 t3svd: Tucker and interior masks', neq(tkm2[:, :n2], lib[3][0]) + float(tkm2[:, n2:].any())
           + neq(ttm2[1:-1, :r2], lib[3][1][1:-1]) + float(ttm2[1:-1, r2:].any()), 0.0)
    record(k, "2 t3svd: leg masks are the input's", neq(ttm2[0], L) + neq(ttm2[-1], R), 0.0)
    record(k, '2 t3svd: tensor', rel(marked_open(out, mout), lib_dense(lib, 'open')))
    record(k, '2 t3svd: Tucker sing. values', rel(np.asarray(ss_n)[:, :n2], lss_n))
    record(k, '2 t3svd: TT sing. values', rel(np.asarray(ss_r)[:, :r2], lss_r))
    record(k, '2 t3svd: down orthogonality', orthogonality(out, mout, 'down'))
    record(k, '2 t3svd: left orthogonality', orthogonality(out, mout, 'left'))
    record(k, '3 t3svd zero off mask', off_mask(out, mout), 0.0)
    if k == 'uneven':
        full_norm = x.norm()
        lost = np.linalg.norm(np.asarray(marked_open(out, mout)) - x.to_dense('open', 'open')) / full_norm
        truncation_note = 'caps really truncate (uneven pattern): relative truncation error %.2f' % lost

    # the change of form
    ragged = F.to_t3(u, m)
    record(k, '2 to_t3', rel(ragged.to_dense(), x.to_dense()))
    if max(ragged.shape) == N:
        u3, m3 = F.from_t3(ragged, n, r)
        back = F.to_t3(u3, m3)
        record(k, '2 from_t3 then to_t3', sum(neq(a, b) for a, b in zip(back.tucker_cores + back.tt_cores,
                                                                        ragged.tucker_cores + ragged.tt_cores)), 0.0)

# rank-deficient input, as a rank increase leaves it: one slot per edge filled, the rest of the marked slots zero
for k, m in PATTERNS.items():
    first = lambda mask: mask & (np.cumsum(mask, axis=-1) <= 1)
    small = Masks(m.shape, first(np.asarray(m.tucker_edge_mask)),
                  np.concatenate([m.left_end()[None], first(np.asarray(m.tt_edge_mask[1:-1])), m.right_end()[None]]))
    g = US[k].masked(small)
    want = lib_object(g, m).to_dense('open', 'open')
    for name in ('down', 'up', 'left', 'right', 't3svd'):
        if name == 't3svd':
            out, mout = J['t3svd'](g, m, np.full(d, n), np.full(d + 1, r))[:2]
            kinds = ('down', 'left')
        else:
            out, mout = J[name](g, m)
            kinds = (name,)
        record(k, '2 rank-deficient: tensor', rel(marked_open(out, mout), want))
        record(k, '2 rank-deficient: orthogonality', max(orthogonality(out, mout, kind) for kind in kinds))
        record(k, '3 rank-deficient: zero off mask', off_mask(out, mout), 0.0)

# ------------------------------------------------------------------ 4. trace counts
for name in J:
    shapes = traces[name]
    n_shapes = len(set(m.shape for m in PATTERNS.values()))
    record('all', '4 %s: traces - distinct shapes' % name, abs(len(shapes) - n_shapes), 0.0)
trace_line = ', '.join('%s %d' % (name, len(traces[name])) for name in J)

# ------------------------------------------------------------------ 5. grad and vmap
count = {'grad': 0, 'vnorm': 0, 'vleft': 0}
target = rng.standard_normal(W)


def loss(u, m):
    count['grad'] += 1
    return jnp.sum((u.masked(m).apply(ww) - target) ** 2)


grad = jax.jit(jax.grad(loss))
for k in SAME_SHAPE:
    u, m = US[k], PATTERNS[k]
    g = grad(u, m)
    record(k, '5 grad zero off mask', off_mask(g, m), 0.0)
    packed = ut3.PackedVectors.pack([ww[i, :, :m.shape[i]] for i in range(d)], N=N)
    lg = jax.grad(lambda x: jnp.sum((x.apply(packed) - target) ** 2))(lib_object(u, m).to_jax())
    lg = UniformT3(lg.tucker_supercore, lg.tt_supercore).masked(m)
    record(k, '5 grad = library grad', max(rel(g.tucker_supercore, lg.tucker_supercore),
                                           rel(g.tt_supercore, lg.tt_supercore)))
record('all', '5 grad traces - 1', abs(count['grad'] - 1), 0.0)

stack = lambda objects: jax.tree.map(lambda *a: jnp.stack(a), *objects)
ub, mb = stack([US[k] for k in SAME_SHAPE]), stack([PATTERNS[k] for k in SAME_SHAPE])


def one_norm(u, m):
    count['vnorm'] += 1
    return u.masked(m).norm()


def one_left(u, m):
    count['vleft'] += 1
    return F.left_orthogonalize(u, m)


norms = jax.jit(jax.vmap(one_norm))(ub, mb)
lefts, mlefts = jax.jit(jax.vmap(one_left))(ub, mb)
for j, k in enumerate(SAME_SHAPE):
    u, m = US[k], PATTERNS[k]
    record(k, '5 vmap norm', rel(norms[j], lib_object(u, m).norm()))
    one, mone = jax.tree.map(lambda a: a[j], (lefts, mlefts))
    record(k, '5 vmap left_orthogonalize', rel(marked_open(one, mone), lib_object(u, m).to_dense('open', 'open')))
    record(k, '5 vmap left: orthogonality', orthogonality(one, mone, 'left'))
    record(k, '5 vmap left: zero off mask', off_mask(one, mone), 0.0)

# ------------------------------------------------------------------ report
names = list(PATTERNS)
print('d=%d, N=%d, n=%d, r=%d, shape=%s, stack C=(). Worst error per check and pattern; 0.0 in a mask row is exact.\n'
      % (d, N, n, r, SHAPE))
print('%-36s' % 'check' + ''.join('%12s' % k for k in names))
for check in sorted(table):
    row = table[check]
    if 'all' in row:
        continue
    print('%-36s' % check + ''.join('%12s' % ('%.1e' % row[k] if k in row else '-') for k in names))
print('\n%s' % truncation_note)
print('4. traces over the %d patterns (2 distinct static shapes): %s' % (len(names), trace_line))
print('5. traces over the %d patterns of one shape: grad %d, vmap norm %d, vmap left_orthogonalize %d'
      % (len(SAME_SHAPE), count['grad'], count['vnorm'], count['vleft']))
print('wall time %.0f s\n' % (time.perf_counter() - T0))
if failures:
    print('%d FAILURES' % len(failures))
    for f in failures:
        print('  ' + f)
else:
    print('ALL CHECKS PASSED')
