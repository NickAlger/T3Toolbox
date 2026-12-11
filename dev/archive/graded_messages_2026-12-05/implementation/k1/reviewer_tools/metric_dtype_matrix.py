"""Reviewer 5's dtype matrix of the private metric core ``jets._metric`` and of the engine's weighted rows (K1 part 2).

    PYTHONPATH=<tree> python -B metric_dtype_matrix.py --api old    # before part 2: the model of the rule against
                                                                    # today's data_metric and today's engine
    PYTHONPATH=<tree> python -B metric_dtype_matrix.py --api new    # part 2 on: jets._metric and the engine too

THE RULE (prose_edits.md §3.9, signed off; ruling 40): the result's dtype is the lowest floating precision of r_X and
every weight given (no floating operand: the default float; on jax capped at jax's float); r_X and each given weight
are cast to it; each square formed in it; (b*b) * (f*f) only when both are given; then * r_X; gamma last, cast to that
dtype (it does not raise it). The model below writes that rule out in numpy and is compared:

1. with today's ``data_metric`` on every single-weight pairing (a block alone through ``blocks_to_weight``'s reshape, a
   full weight alone): dtype equal and values BITWISE (this is the battery's claim, note §3 check 5);
2. (--api new) with ``jets._metric(r_X, block_X, full_X, gamma, xnp)`` on every pairing, both weights included:
   dtype equal, values bitwise against the model's order of operations;
3. through the engine (f and w_tilde, apply kind): cores float32 or float64, each weight float32, float64, int64 or
   absent, an entries block as a Python float; the output dtype must be the lowest floating precision of every counted
   input (cores, sample, y, each weight given), as today with one weight;
4. jax: a jax block weight with everything else numpy gives a jax result, and under jax.jit (a traced block weight)
   it runs (the block weight must be among the inputs the engine reads its backend off).
"""
import argparse
import itertools
import sys

import numpy as np

import t3toolbox.backend.jets as jets
import t3toolbox.backend.sampling_variables as sv

FAILS = []
COUNT = [0]


def report(label, ok, detail=''):
    COUNT[0] += 1
    if not ok:
        FAILS.append(label)
        print('FAIL', label, detail)


DTYPES = {'int64': np.int64, 'float32': np.float32, 'float64': np.float64}


def rule_dtype(*arrays):
    floats = [np.dtype(a.dtype) for a in arrays if a is not None and hasattr(a, 'dtype')
              and np.issubdtype(np.dtype(a.dtype), np.floating)]
    return min(floats, key=lambda t: t.itemsize) if floats else np.dtype(float)


def model(r, b, f, gamma, n_lead):
    """The rule written out: b on r's n_lead leading axes (left-aligned), f elementwise."""
    dt = rule_dtype(r, b, f)
    r = np.asarray(r, dtype=dt)
    bb = None if b is None else np.asarray(b, dtype=dt)
    ff = None if f is None else np.asarray(f, dtype=dt)
    bb = None if bb is None else (bb * bb).reshape(bb.shape + (1,) * (r.ndim - n_lead))
    ff = None if ff is None else ff * ff
    w = bb if ff is None else (ff if bb is None else bb * ff)
    out = r if w is None else w * r
    if gamma is not None:
        out = np.asarray(gamma, dtype=dt) * out
    return out


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def core_matrix(api):
    rng = np.random.default_rng(0)
    F, W = (3,), (4,)
    for rt, bt, ft, gm in itertools.product(('int64', 'float32', 'float64'), (None, 'int64', 'float32', 'float64'),
                                            (None, 'int64', 'float32', 'float64'), (None, 'py', 'f64', 'f32')):
        mk = lambda t, s: None if t is None else ((rng.integers(1, 4, s) if t == 'int64' else
                                                   (0.5 + rng.random(s))).astype(DTYPES[t]))
        r = mk(rt, F + W)
        b, f = mk(bt, F), mk(ft, F + (1,))
        gamma = {None: None, 'py': 2.5, 'f64': np.float64(2.5), 'f32': np.asarray(2.5, dtype=np.float32)}[gm]
        label = 'r %s, block %s, full %s, gamma %s' % (rt, bt, ft, gm)
        want = model(r, b, f, gamma, 1)
        if b is None or f is None:                      # a single weight: today's data_metric defines it
            one = f if b is None else b.reshape(F + (1,))
            old = jets.data_metric(r, one, gamma)
            report('model vs data_metric ' + label, same_bits(want, old),
                   'model %s, data_metric %s' % (want.dtype, np.asarray(old).dtype))
        if api == 'new':
            got = jets._metric(r, b, f, gamma, np)
            report('_metric vs model ' + label, same_bits(got, want),
                   '_metric %s, model %s, max diff %.3g' % (np.asarray(got).dtype, want.dtype,
                                                           float(np.max(np.abs(np.asarray(got, float)
                                                                               - np.asarray(want, float))))))


def engine_matrix(api):
    rng = np.random.default_rng(1)
    d, N, order, W = 3, (3, 4, 2), (2,), (3,)
    nD, rL = (2, 2, 2), (1, 2, 2, 1)
    F = (3,)
    for ct, bt, ft, kind in itertools.product(('float32', 'float64'), (None, 'int64', 'float32', 'float64'),
                                              (None, 'int64', 'float32', 'float64'), ('apply', 'entries')):
        if api == 'old' and bt is not None and ft is not None:
            continue
        dt = DTYPES[ct]
        D = [rng.standard_normal((nD[i], N[i])).astype(dt) for i in range(d)]
        L = [rng.standard_normal((rL[i], nD[i], rL[i + 1])).astype(dt) for i in range(d)]
        o = order if kind == 'apply' else ()
        Fk = F if kind == 'apply' else ()
        smp = ([rng.standard_normal(F + W + (n,)).astype(dt) for n in N] if kind == 'apply'
               else np.stack([rng.integers(0, n, size=W) for n in N]))
        y = rng.standard_normal(Fk + W).astype(dt)
        mk = lambda t, s: None if t is None else ((rng.integers(1, 4, s) if t == 'int64' else
                                                   (0.5 + rng.random(s))).astype(DTYPES[t]))
        b, f = mk(bt, Fk), mk(ft, Fk + W)
        if api == 'new':
            kw = dict(block_weight=b, full_weight=f)
        else:
            kw = dict(weight=f if b is None else jets.blocks_to_weight(kind, o, b, y))
        out = sv.sampling_variables(kind, (D, L), smp, ('f', 'w_tilde'), order=o, y=y, **kw)
        expect = rule_dtype(D[0], y, b, f, *(smp if kind == 'apply' else []))
        label = 'engine %s cores %s block %s full %s' % (kind, ct, bt, ft)
        for nm, v in zip(('f', 'w_tilde'), out):
            report(label + ' ' + nm, np.asarray(v).dtype == expect, 'got %s, expected %s' % (np.asarray(v).dtype,
                                                                                            expect))
    if api == 'new':                                    # an entries block as a Python float: not counted, as a number
        D = [rng.standard_normal((2, n)).astype(np.float32) for n in N]
        L = [rng.standard_normal((rL[i], 2, rL[i + 1])).astype(np.float32) for i in range(d)]
        idx = np.stack([rng.integers(0, n, size=W) for n in N])
        (f32,) = sv.sampling_variables('entries', (D, L), idx, ('f',), y=np.ones(W, np.float32), block_weight=2.0)
        report('engine entries, float32, block a Python float', np.asarray(f32).dtype == np.float32,
               str(np.asarray(f32).dtype))


def jax_checks(api):
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        print('jax absent: skipped')
        return
    rng = np.random.default_rng(2)
    d, N, W, order = 3, (3, 4, 2), (3,), (2,)
    D = [rng.standard_normal((2, n)) for n in N]
    L = [rng.standard_normal(s) for s in ((1, 2, 2), (2, 2, 2), (2, 2, 1))]
    smp = [rng.standard_normal((3,) + W + (n,)) for n in N]
    y = [rng.standard_normal((3,) + W + (n,)) for n in N]
    b = 0.5 + rng.random((d, 3))
    if api == 'new':
        call = lambda bb: sv.sampling_variables('probe', (D, L), smp, ('f',), order=order, y=y, block_weight=bb)[0]
    else:
        call = lambda bb: sv.sampling_variables('probe', (D, L), smp, ('f',), order=order, y=y,
                                                weight=jets.blocks_to_weight('probe', order, bb, y))[0]
    out = call(jnp.asarray(b))
    report('jax block weight, numpy rest: jax out', isinstance(out, jax.Array), type(out).__name__)
    try:
        jitted = jax.jit(call)(jnp.asarray(b))
        report('jax.jit over the block weight runs', True)
        report('jit: the numbers (float32 default)', bool(np.allclose(np.asarray(jitted), np.asarray(call(b)),
                                                                       rtol=1e-4)))
    except Exception as e:                              # noqa: BLE001
        report('jax.jit over the block weight runs', False, '%s: %s' % (type(e).__name__, str(e)[:200]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', choices=('old', 'new'), required=True)
    args = ap.parse_args()
    core_matrix(args.api)
    engine_matrix(args.api)
    jax_checks(args.api)
    print('%d checks, %d failed' % (COUNT[0], len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
