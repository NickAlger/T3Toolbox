#!/usr/bin/env python3
"""Reviewer 9: the batch's methods on part 4's tree (`take`, `check`, `data_metric`, `pack_batch`, the pytree, one
compilation across draws), each against index loops or a table written here.

    PYTHONPATH=<part 4's tree> python -B r9_batch_methods.py [--no-jax]

- take, W = (3, 4), flat indices [0, 5, 6, 11, 7]: y gathered (loops over the flat index, unravelled); the full weight
  with W axes (3, 4), (3, 1), (1, 4) broadcast then gathered, (1, 1) kept as one axis of 1 (no gather); the block weight
  the same object; the scale n / b, times a batch's own; drawn_indices; probe ragged and mode-leading (packed), apply,
  entries; the raise (ValueError) for a full weight or y with fewer axes than the sample stack needs.
- check: every legal form passes; every refusal is a ValueError (a TypeError for a block weight given as a tuple or a
  list), each input good in every respect but one (the good batch is checked first).
- data_metric: the metric of the batch's kind, gamma * b^2 * f^2 * r, against loops; an r with a stack K passes with a
  block weight alone and raises with a full weight (the batch's full weight has no K axis).
- pack_batch: a probe y and full weight packed by pack_vectors (loops: the real slots, zero padding), the sample as
  pack_sample, the block weight / apply data / entries index / scale / indices untouched (the same objects), a packed
  member kept (the same object), N=None the largest mode size; the refusals, each a ValueError before anything is
  packed: y's or the full weight's mode sizes not the sample's (a mode, and the number of modes), modes whose size-1
  pattern differs (the message names np.broadcast_to), N below the largest mode size.
- the pytree: leaves (sample, y, block_weight, full_weight, minibatch_scale, drawn_indices), aux (kind, order); a round
  trip; a jitted query traced once across draws (new values of every leaf) and again for another order.
- the frontend: the six two-weight names re-exported from t3toolbox.fitting are the backend's functions.
"""
import sys

import numpy as np

SHAPE = (4, 5, 6)
W = (3, 4)
IDX = np.array([0, 5, 6, 11, 7])
FAIL, PASS = [], [0]


def check(cond, what):
    if cond:
        PASS[0] += 1
    else:
        FAIL.append(what)
        print('FAIL', what)


def raises(fn, err, what, needle=None):
    try:
        fn()
    except err as exc:
        check(needle is None or needle in str(exc), what + (' (message names %r)' % needle if needle else ''))
        return
    except Exception as exc:                                    # noqa: BLE001
        check(False, '%s: %s instead of %s: %s' % (what, type(exc).__name__, err.__name__, str(exc)[:160]))
        return
    check(False, what + ': accepted')


def passes(fn, what):
    try:
        fn()
        check(True, what)
    except Exception as exc:                                    # noqa: BLE001
        check(False, '%s: raised %s: %s' % (what, type(exc).__name__, str(exc)[:160]))


def LSB(*a, **k):
    import t3toolbox.backend.fitting as bfit
    return bfit.LeastSquaresBatch(*a, **k)


def problem(kind, order, rng, Wsh=W, C=()):
    F = tuple(n + 1 for n in order)
    m = len(order)
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=Wsh) for n in SHAPE])
    else:
        sample = [rng.standard_normal(((2,) * m) + Wsh + (n,)) for n in SHAPE]
    if kind == 'probe':
        y = [rng.standard_normal(F + Wsh + C + (n,)) for n in SHAPE]
        block = 0.5 + rng.random((3,) + F)
    elif kind == 'apply':
        y = rng.standard_normal(F + Wsh + C)
        block = 0.5 + rng.random(F)
    else:
        y = rng.standard_normal(Wsh + C)
        block = np.asarray(0.7)
    return F, m, sample, y, block


def full_of(kind, F, pattern, rng, C=()):
    if kind == 'probe':
        return [0.5 + rng.random(F + pattern + C + (n,)) for n in SHAPE]
    return 0.5 + rng.random((F if kind == 'apply' else ()) + pattern + C)


def gathered_by_loops(a, m, lead, idx):
    '''a's W axes (at lead + m, each 1 or W's size) gathered at the flat idx (unravelled over W), size-1 read at 0.'''
    a = np.asarray(a)
    s = lead + m
    pre, post = a.shape[:s], a.shape[s + len(W):]
    out = np.empty(pre + (len(idx),) + post)
    for k, flat in enumerate(idx):
        w = np.unravel_index(flat, W)
        sel = tuple(0 if a.shape[s + j] == 1 else w[j] for j in range(len(W)))
        out[(slice(None),) * s + (k,)] = a[(slice(None),) * s + sel]
    return out


# ---------------------------------------------------------------------------------------------------------------------
def take_tests():
    rng = np.random.default_rng(1)
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (1,)), ('entries', ())):
        F, m, sample, y, block = problem(kind, order, rng)
        for pattern in ((3, 4), (3, 1), (1, 4), (1, 1)):
            full = full_of(kind, F, pattern, rng)
            for packed in ((False, True) if kind == 'probe' else (False,)):
                tag = 'take %s%s full W %s %s' % (kind, order, pattern, 'packed' if packed else 'ragged')
                yy, ff = y, full
                if packed:                                      # mode-leading arrays need one edge: pad to 6
                    yy = np.stack([np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 6 - a.shape[-1])]) for a in y])
                    ff = np.stack([np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 6 - a.shape[-1])]) for a in full])
                for scale in (None, 3.0):
                    b = LSB(kind, order, sample, yy, block_weight=block, full_weight=ff, minibatch_scale=scale)
                    sub = b.take(IDX)
                    check(sub.block_weight is block, tag + ' block weight passed through (the same object)')
                    check(sub.kind == kind and sub.order == tuple(order), tag + ' kind and order kept')
                    n = int(np.prod(W))
                    want_scale = (n / len(IDX)) * (1.0 if scale is None else scale)
                    check(np.isclose(float(sub.minibatch_scale), want_scale, rtol=0, atol=0), tag + ' the scale')
                    check(np.array_equal(sub.drawn_indices, IDX), tag + ' drawn_indices')
                    lead = 1 if packed else 0
                    ys = [yy] if packed or kind != 'probe' else y
                    fs = [ff] if packed or kind != 'probe' else full
                    sy = [sub.y] if packed or kind != 'probe' else sub.y
                    sf = [sub.full_weight] if packed or kind != 'probe' else sub.full_weight
                    check(all(np.array_equal(g, gathered_by_loops(a, m, lead, IDX)) for g, a in zip(sy, ys)),
                          tag + ' y gathered (loops)')
                    if pattern == (1, 1):
                        exp = [np.reshape(a, a.shape[:lead + m] + (1,) + a.shape[lead + m + 2:]) for a in fs]
                        check(all(np.array_equal(g, e) for g, e in zip(sf, exp)), tag + ' full weight kept, one 1')
                    else:
                        check(all(np.array_equal(g, gathered_by_loops(a, m, lead, IDX)) for g, a in zip(sf, fs)),
                              tag + ' full weight broadcast and gathered (loops)')
        # the raise: a full weight with fewer axes than the sample stack needs (M-arc decision 18)
        if kind == 'probe':
            short = [np.ones(F + (n,)) for n in SHAPE]
        else:
            short = np.ones(F) if F else np.ones(())
        raises(lambda: LSB(kind, order, sample, y, full_weight=short).take(IDX), ValueError,
               'take %s%s a full weight with too few axes' % (kind, order))
    # a draw of a draw: the scale multiplies, the indices are relative
    F, m, sample, y, block = problem('apply', (), rng)
    sub = LSB('apply', (), sample, y).take(IDX).take(np.array([1, 3]))
    check(np.isclose(float(sub.minibatch_scale), 12 / 5 * 5 / 2), 'take of a take: scales multiply')


# ---------------------------------------------------------------------------------------------------------------------
def check_tests():
    rng = np.random.default_rng(2)
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('entries', ())):
        for C in ((), (2,)):
            F, m, sample, y, block = problem(kind, order, rng, Wsh=(4,), C=C)
            probe = kind == 'probe'
            nW = 1
            tag = 'check %s%s C%s' % (kind, order, C)
            each = (lambda g, v: [g(a) for a in v]) if probe else (lambda g, v: g(v))
            yC1 = each(lambda a: np.take(a, [0], axis=m + nW) if C else a, y)
            good = dict(block_weight=block, full_weight=full_of(kind, F, (4,), rng, C))

            def run(yv=y, **over):
                kw = dict(good, **over)
                return lambda: LSB(kind, order, sample, yv, **kw).check(SHAPE, stack_shape=C)
            passes(run(), tag + ' good')
            for label, full in (('W of 1', full_of(kind, F, (1,), rng, C)),
                                ('C of 1', full_of(kind, F, (4,), rng, (1,) * len(C))),
                                ('W and C of 1', full_of(kind, F, (1,), rng, (1,) * len(C))),
                                ('None', None)):
                passes(run(full_weight=full), tag + ' full weight ' + label)
            passes(run(block_weight=None), tag + ' no block weight')
            if C:
                passes(run(yv=yC1), tag + ' y C of 1')
                raises(run(yv=each(lambda a: np.take(a, 0, axis=m + nW), y)), ValueError, tag + ' y without C')
                raises(run(full_weight=full_of(kind, F, (4,), rng, (3,))), ValueError, tag + ' full weight C of 3')
            raises(run(yv=each(lambda a: np.take(a, [0], axis=m), y)), ValueError, tag + ' y W of 1')
            raises(run(yv=each(lambda a: a[None], y)), ValueError, tag + ' y rank + 1 (a K axis)')
            fw = good['full_weight']
            raises(run(full_weight=each(lambda a: a[None], fw)), ValueError, tag + ' full weight rank + 1 (K)')
            if m:
                raises(run(yv=each(lambda a: a[:1], y)), ValueError, tag + ' y jet axis of 1')
                raises(run(full_weight=each(lambda a: a[:1], fw)), ValueError, tag + ' full weight jet axis of 1')
            if probe:
                raises(run(yv=[a[..., :1] for a in y]), ValueError, tag + ' y edge of 1')
                raises(run(full_weight=[a[..., :1] for a in fw]), ValueError, tag + ' full weight edge of 1')
                raises(run(full_weight=fw[:2]), ValueError, tag + ' full weight of d - 1 arrays')
                mixed = [full_of(kind, F, (1,), rng, C)[0]] + fw[1:]
                raises(run(full_weight=mixed), ValueError, tag + ' full weight modes of two W patterns', 'broadcast_to')
                one = np.stack([a[..., :4] for a in fw])[:1]
                raises(run(full_weight=one), ValueError, tag + ' a mode-leading full weight with a mode axis of 1')
            # the block weight
            if probe:
                wrong = [np.ones((3,) + F + (1,)), np.ones((2,) + F), np.ones(F) if F else np.ones(1)]
                if order == (2,):
                    wrong.append(np.ones(3))                    # the per-slot table at d = n + 1
            elif kind == 'apply':
                wrong = [np.ones(F + (1,)), np.ones((3,) + F)] + ([np.ones(3)] if not F else [])
            else:
                wrong = [np.ones(1), np.ones((4,))]
            for bw in wrong:
                raises(run(block_weight=bw), ValueError, tag + ' block weight of shape %s' % (np.shape(bw),))
            tb = tuple(np.atleast_1d(block))
            raises(run(block_weight=tb), TypeError, tag + ' block weight a tuple')
            raises(run(block_weight=list(tb)), TypeError, tag + ' block weight a list')


# ---------------------------------------------------------------------------------------------------------------------
def metric_tests():
    rng = np.random.default_rng(3)
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', (2,)), ('entries', ())):
        F, m, sample, y, block = problem(kind, order, rng, Wsh=(4,))
        full = full_of(kind, F, (1,), rng)
        r = [rng.standard_normal(a.shape) for a in y] if kind == 'probe' else rng.standard_normal(np.shape(y))
        for b, f, scale in ((None, None, None), (block, None, None), (None, full, 2.0), (block, full, 0.5)):
            batch = LSB(kind, order, sample, y, block_weight=b, full_weight=f, minibatch_scale=scale)
            got = batch.data_metric(r)
            rs = r if kind == 'probe' else [r]
            gs = got if kind == 'probe' else [got]
            fs = f if (kind == 'probe' and f is not None) else [f] * len(rs)
            ok = True
            for i, (ri, gi, fi) in enumerate(zip(rs, gs, fs)):
                for idx in np.ndindex(ri.shape):
                    bw = 1.0 if b is None else float(np.asarray(b)[((i,) if kind == 'probe' else ()) + idx[:m]])
                    fv = 1.0 if fi is None else float(fi[tuple(0 if s == 1 else j for s, j in zip(fi.shape, idx))])
                    want = (1.0 if scale is None else scale) * (bw * bw * fv * fv) * ri[idx]
                    ok = ok and np.isclose(gi[idx], want, rtol=1e-15, atol=0)
            check(ok, 'data_metric %s%s b=%s f=%s scale=%s against loops' % (kind, order, b is not None,
                                                                               f is not None, scale))
        # K: an r with a stack of directions (2,) after W
        rk = [rng.standard_normal(a.shape[:m + 1] + (2,) + a.shape[m + 1:]) for a in y] if kind == 'probe' \
            else rng.standard_normal(np.shape(y)[:m + 1] + (2,))
        passes(lambda: LSB(kind, order, sample, y, block_weight=block).data_metric(rk),
               'data_metric %s%s an r with K and the block weight alone' % (kind, order))
        raises(lambda: LSB(kind, order, sample, y, full_weight=full).data_metric(rk), ValueError,
               'data_metric %s%s an r with K and a full weight' % (kind, order))


# ---------------------------------------------------------------------------------------------------------------------
def pack_tests():
    import t3toolbox.backend.uniform_fitting as uf
    rng = np.random.default_rng(4)
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', (1,)), ('entries', ())):
        F, m, sample, y, block = problem(kind, order, rng, Wsh=(4,))
        full = full_of(kind, F, (1,), rng)
        for N in (None, 6, 9):
            if kind == 'entries' and N is not None:
                continue
            b = LSB(kind, order, sample, y, block_weight=block, full_weight=full, minibatch_scale=2.0,
                    drawn_indices=np.arange(4))
            p = uf.pack_batch(b, N)
            tag = 'pack_batch %s%s N=%s' % (kind, order, N)
            check(p.block_weight is block, tag + ' block weight untouched')
            check(p.minibatch_scale == 2.0 and p.drawn_indices is b.drawn_indices, tag + ' scale, indices untouched')
            check(p.kind == kind and p.order == tuple(order), tag + ' kind, order')
            if kind == 'entries':
                check(p.sample is sample and p.y is y and p.full_weight is full, tag + ' entries untouched')
                continue
            NN = max(SHAPE) if N is None else N
            check(np.shape(p.sample)[-1] == NN and np.shape(p.sample)[0] == 3, tag + ' the sample packed to N')
            if kind == 'apply':
                check(p.y is y and p.full_weight is full, tag + ' apply data and full weight untouched')
                continue
            for name, ragged, packed in (('y', y, p.y), ('full weight', full, p.full_weight)):
                ok = np.shape(packed) == (3,) + ragged[0].shape[:-1] + (NN,)
                for i, a in enumerate(ragged):
                    ok = ok and np.array_equal(packed[i, ..., :a.shape[-1]], a) and \
                        not np.any(packed[i, ..., a.shape[-1]:])
                check(ok, tag + ' %s packed: the real slots, zero padding (loops)' % name)
        if kind != 'probe':
            continue
        # a packed member kept
        import t3toolbox.backend.ut3_operations as ut3o
        yp = ut3o.pack_vectors(y, 6)
        p = uf.pack_batch(LSB(kind, order, sample, yp, block_weight=block), 6)
        check(p.y is yp, 'pack_batch %s%s a packed y kept (the same object)' % (kind, order))
        # refusals, before anything is packed
        tag = 'pack_batch %s%s refuses' % (kind, order)
        wide = [y[0], np.concatenate([y[1], y[1][..., :1]], axis=-1), y[2]]
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, wide)), ValueError, tag + ' y mode 1 of another size')
        fwide = [full[0], np.concatenate([full[1], full[1][..., :1]], axis=-1), full[2]]
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, y, full_weight=fwide)), ValueError,
               tag + ' full weight mode 1 of another size')
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, y[:2])), ValueError, tag + ' y of d - 1 modes')
        mixed = [full[0], np.broadcast_to(full[1], full[1].shape[:m] + (4,) + full[1].shape[m + 1:]).copy(), full[2]]
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, y, full_weight=mixed)), ValueError,
               tag + ' full weight modes of two W patterns', 'broadcast_to')
        ymixed = [y[0], y[1][(slice(None),) * m + (slice(0, 1),)], y[2]]
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, ymixed)), ValueError,
               tag + ' y modes of two shapes', 'broadcast_to')
        raises(lambda: uf.pack_batch(LSB(kind, order, sample, y), 5), ValueError, tag + ' N below the largest size')


# ---------------------------------------------------------------------------------------------------------------------
def pytree_tests():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        print('no jax: the pytree tests skipped')
        return
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.manifold as t3m
    jax.config.update('jax_enable_x64', True)
    rng = np.random.default_rng(5)
    F, m, sample, y, block = problem('probe', (1,), rng, Wsh=(6,))
    full = full_of('probe', F, (1,), rng)
    b = LSB('probe', (1,), sample, y, block_weight=block, full_weight=full, minibatch_scale=2.0)
    leaves, tree = jax.tree_util.tree_flatten(b)
    n_leaves = len(jax.tree_util.tree_leaves(sample)) + 3 + 1 + 3 + 1          # sample, y, block, full, scale
    check(len(leaves) == n_leaves, 'pytree: %d leaves (sample, y, block, full, scale; drawn_indices None)'
          % len(leaves))
    back = jax.tree_util.tree_unflatten(tree, leaves)
    check(back.kind == 'probe' and back.order == (1,) and back.block_weight is block and
          all(p is q for p, q in zip(back.full_weight, full)), 'pytree round trip')
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    frame = jax.tree_util.tree_map(jnp.asarray, t3m.MANIFOLD.frame(x).data)
    traces = []

    @jax.jit
    def q(frame, batch):
        traces.append(1)
        (f, ybs), _ = bfit.LeastSquaresOracle().query(frame, batch, ('f', 'y_block_sumsq'))
        return f, ybs
    to_j = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    full_b = to_j(b)
    draws = [full_b.take(jnp.asarray(rng.choice(6, size=3, replace=False))) for _ in range(3)]
    for d in draws:
        q(frame, d)
    check(len(traces) == 1, 'one trace across three draws (got %d)' % len(traces))
    other = to_j(LSB('probe', (1,), sample, y, block_weight=0.5 + rng.random(block.shape), full_weight=full))
    q(frame, other.take(jnp.asarray([0, 1, 2])))
    check(len(traces) == 1, 'new weight values: no new trace (got %d)' % len(traces))
    F0, _, s0, y0, b0 = problem('probe', (), rng, Wsh=(6,))
    q(frame, to_j(LSB('probe', (), s0, y0, block_weight=b0)).take(jnp.asarray([0, 1, 2])))
    check(len(traces) == 2, 'another order: a new trace (got %d)' % len(traces))


def frontend_tests():
    import t3toolbox.fitting as fitting
    import t3toolbox.backend.jets as jets
    for name in ('probe_data_metric', 'apply_data_metric', 'entries_data_metric', 'derivative_block_weight_to_taylor',
                 'prepare_probe_derivative_data', 'prepare_apply_derivative_data'):
        check(getattr(fitting, name, None) is getattr(jets, name) and name in fitting.__all__,
              't3toolbox.fitting re-exports %s' % name)


if __name__ == '__main__':
    take_tests()
    check_tests()
    metric_tests()
    pack_tests()
    if '--no-jax' not in sys.argv:
        pytree_tests()
    frontend_tests()
    print('r9_batch_methods: %d passed, %d failed' % (PASS[0], len(FAIL)))
    sys.exit(1 if FAIL else 0)
