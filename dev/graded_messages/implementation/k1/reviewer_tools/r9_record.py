#!/usr/bin/env python3
"""Reviewer 9: what every fit computed before K1, recorded independently of the implementer's battery (k1/battery.py),
and compared with part 4's tree.

    PYTHONPATH=<tree> python -B r9_record.py OUT_PREFIX old      # a `git archive` of 282b46a9 (the tree before K1)
    PYTHONPATH=<tree> python -B r9_record.py OUT_PREFIX part3    # part 3's tree (the batch one-weight, `weight=`, the
                                                                 #   oracle fieldless, the bridge): a dry run of the
                                                                 #   plumbing; probe rows with a block weight refuse
    PYTHONPATH=<tree> python -B r9_record.py OUT_PREFIX new      # part 4's tree (block_weight=, full_weight=)
    python3 r9_record.py --compare OLD_PREFIX NEW_PREFIX [--only PREFIX]
    python3 r9_record.py --pairs NEW_PREFIX        # P4-5: a packed old-form probe dataset == the ragged one, bitwise
    python3 r9_record.py --self-test                # the tolerance classes against real keys

Not a test. Every input is drawn from a seeded generator per case (data built by hand from `to_dense()` and
`np.einsum`, never by the sampling layer), so the trees see the same numbers. The one place the trees differ is the
adapter `_Api` (how a batch is made, drawn, packed, checked; how a weight is passed: `old`/`part3` one weight,
`blocks_to_weight(b) * f`; `new` `block_weight=b`, `full_weight=f`; derivative data through `prepare_derivative_data`
with `blocks_to_weight(b)` against `prepare_{probe,apply}_derivative_data(order, y, b)`). Keys and arrays are the same
on every tree; the weights themselves are never stored (their form changes), only what they do (`data_metric` of a
fixed `r`, the oracle's outputs, the packed full weight).

What it covers that k1/battery.py does not (its rows are kept small; the battery is the implementer's):
- the oracle (`f`, `g`, `JtJp`, `Jp`, `Jp_norm_sq`, `Kp`, `r`, `r_block_sumsq`, `y_block_sumsq`, `f_resolution`) with
  full weights of the forms the battery lacks: one per coordinate (`W` of 1), one per element of a stack (`C` full, `y`
  separate per element), an old full-form weight with a size-1 jet axis or edge (written out on part 4), both weights
  with a `W`-of-1 full weight; the sums-only queries (`('y_block_sumsq',)`, `('f_resolution',)`); uniform stacked;
- `take` with a multi-axis `W` (3, 4) and full weights `(3, 1)`, `(1, 4)`, `(1, 1)` on `W`; the drawn batch's
  `data_metric`; `check`'s verdicts on every legal weight; `pack_batch` with a full weight (the packed array);
- the backend optimizers on the harness's patterns (`tests/_fits.py` written out here, not imported): derivative fits
  of the three kinds with no weight and with a block weight, a uniform derivative fit, a full weight per sample, both
  weights, corewise, `hessian='exact'`, `mc_sgd` and `adam` through the default draw (which takes the full weight),
  `gradient_descent`; the stacked local model (shared `y`, separate `y`);
- the frontend in the 2026.5.0 call form with each old weight form (plain probe `(d,)`, `[w]`, extra rows, none; a
  derivative kind's matrix, bare vector (at `d = n + 1` too), column, row, none; apply and entries derivatives), on a
  uniform `x0` with ragged and with packed probe data (P4-5), `val_sample`/`val_data`, `mc_sgd` and `adam` with and
  without a draw, a stacked `x0`; and the new call form with a full weight through the frontend.

Compared (`--compare`): keys and notes equal; every array bitwise, except: the rows tagged `both` (`b^2 f^2` against
`(b f)^2`) and, on the uniform layout, `y_block_sumsq` and `f_resolution` (one reduction over the padded array) to
1e-13 relative; optimizer rows (`opt/`, `fe/`) bitwise where they are, else on what they promise: the loss history and
the dense tensor to 1e-10 relative, the counts and the stop reason exactly. The tags are tested against the keys by
`--self-test` (the battery's never matched).
"""
import itertools
import json
import sys
import traceback

import numpy as np

SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
RTOL_ROUNDING, RTOL_OPT = 1e-13, 1e-10
LOG = []


# ---------------------------------------------------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------------------------------------------------
class _Api:
    def __init__(self, form):
        assert form in ('old', 'part3', 'new'), form
        self.form = form
        import t3toolbox.backend.fitting as bfit
        import t3toolbox.backend.jets as jets
        import t3toolbox.backend.uniform_fitting as uf
        import t3toolbox.backend.optimizers as bopt
        self.bfit, self.jets, self.uf, self.bopt = bfit, jets, uf, bopt

    def oracle(self, kind, order):
        return self.bfit.LeastSquaresOracle(kind, tuple(order)) if self.form == 'old' else self.bfit.LeastSquaresOracle()

    def _one_weight(self, kind, order, y, block, full):
        w = None if block is None else self.jets.blocks_to_weight(kind, tuple(order), np.asarray(block), y)
        if full is None:
            return w
        if w is None:
            return full
        if kind == 'probe':
            return [w[i] * full[i] for i in range(len(full))]
        return w * full

    def batch(self, kind, order, sample, y, block=None, full_old=None, full_new=None, scale=None):
        '''A batch; the full weight as the old tree takes it (`full_old`) and as part 4 takes it (`full_new`, the same
        values written out where the old one had a size-1 structural axis; default `full_old`).'''
        B = self.bfit.LeastSquaresBatch
        order = tuple(order)
        if self.form == 'new':
            return B(kind, order, sample, y, block_weight=block,
                     full_weight=full_old if full_new is None else full_new, minibatch_scale=scale)
        w = self._one_weight(kind, order, y, block, full_old)
        if self.form == 'old':
            return B(sample, y, w, scale)
        return B(kind, order, sample, y, weight=w, minibatch_scale=scale)

    def derivative_batch(self, kind, order, sample, y_d, block=None, validation=None):
        '''Derivative data along the lines: the Taylor data and the weight. kind is probe or apply.'''
        o = (int(order),)
        if self.form == 'new':
            prep = (self.jets.prepare_probe_derivative_data if kind == 'probe'
                    else self.jets.prepare_apply_derivative_data)
            y, b, v = prep(o, y_d, None if block is None else np.asarray(block), validation)
            return self.bfit.LeastSquaresBatch(kind, o, sample, y, block_weight=b), v
        w = None if block is None else self.jets.blocks_to_weight(kind, o, np.asarray(block), y_d)
        y, w, v = self.jets.prepare_derivative_data(kind, o, y_d, w, validation)
        B = self.bfit.LeastSquaresBatch
        return (B(sample, y, w) if self.form == 'old' else B(kind, o, sample, y, weight=w)), v

    def take(self, oracle, batch, indices):
        return oracle.take(batch, indices) if self.form == 'old' else batch.take(indices)

    def data_metric(self, batch, r):
        return batch.data_metric(r)

    def check(self, oracle, batch, shape, stack_shape=()):
        if self.form == 'old':
            return oracle.check_batch(batch, shape, stack_shape=stack_shape)
        return batch.check(shape, stack_shape=stack_shape)

    def pack(self, kind, order, batch, N):
        if self.form == 'old':
            return self.uf.pack_batch(kind, tuple(order), batch, N)
        return self.uf.pack_batch(batch, N)

    def packed_full(self, batch):
        return batch.full_weight if self.form == 'new' else batch.weight


# ---------------------------------------------------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------------------------------------------------
class _Record:
    def __init__(self):
        self.arrays, self.notes = {}, {}

    def put(self, key, value):
        if value is None:
            self.notes[key] = 'None'
        elif isinstance(value, (tuple, list)):
            self.notes[key] = 'seq%d' % len(value)
            for i, v in enumerate(value):
                self.put('%s/%d' % (key, i), v)
        elif isinstance(value, dict):
            for k in sorted(value):
                self.put('%s/%s' % (key, k), value[k])
        elif isinstance(value, str):
            self.notes[key] = value
        else:
            self.arrays[key] = np.asarray(value)

    def error(self, key, exc):
        self.notes[key] = 'raises %s' % type(exc).__name__
        LOG.append('%s: %s: %s' % (key, type(exc).__name__, str(exc)[:300]))


def guarded(rec, key, fn):
    try:
        fn()
    except Exception as exc:                                  # noqa: BLE001 -- recorded, compared as a note
        rec.error(key, exc)


# ---------------------------------------------------------------------------------------------------------------------
# Data, by hand: the dense tensor and einsum (never the sampling layer)
# ---------------------------------------------------------------------------------------------------------------------
def _dense(x):
    return np.asarray(x.to_dense())


def _contract(T, vecs, keep):
    '''T (C + SHAPE) against vecs[i] (W + (N_i,)) on every mode but `keep` (None: all): W + C + ((N_keep,) | ()).'''
    d = len(SHAPE)
    C = T.ndim - d
    letters = 'abc'
    cs = 'pq'[:C]
    out = T
    sub_T = cs + letters
    ops, subs = [T], [sub_T]
    for i in range(d):
        if i != keep:
            ops.append(vecs[i])
            subs.append('W' + letters[i])
    res = 'W' + cs + (letters[keep] if keep is not None else '')
    return np.einsum(','.join(s.replace('W', '...') for s in subs) + '->' + res.replace('W', '...'), *ops)


def _line_coefficients(T, ww, pp, keep, n):
    '''Taylor coefficients 0..n in s of T contracted with w_i + s p_i on every mode but keep: (n+1,) + W + C + ....'''
    d = len(SHAPE)
    modes = [i for i in range(d) if i != keep]
    coeffs = []
    for k in range(n + 1):
        total = None
        for chosen in itertools.combinations(modes, k):
            vecs = [pp[i] if i in chosen else ww[i] for i in range(d)]
            term = _contract(T, vecs, keep)
            total = term if total is None else total + term
        coeffs.append(total if total is not None else 0.0 * _contract(T, ww, keep))
    return np.stack(coeffs)


def _derivatives(T, ww, pp, kind, n, rng, noise=0.05):
    '''Derivative data along the lines (k! times the Taylor coefficient), plus noise: probe d arrays, apply one.'''
    fact = np.array([float(np.prod(range(1, k + 1))) for k in range(n + 1)])
    if kind == 'probe':
        out = []
        for i in range(len(SHAPE)):
            c = _line_coefficients(T, ww, pp, i, n)
            c = c * fact.reshape((-1,) + (1,) * (c.ndim - 1))
            out.append(c + noise * rng.standard_normal(c.shape))
        return out
    c = _line_coefficients(T, ww, pp, None, n)
    c = c * fact.reshape((-1,) + (1,) * (c.ndim - 1))
    return c + noise * rng.standard_normal(c.shape)


def _one_hot(index):
    return [np.eye(n)[index[i]] for i, n in enumerate(SHAPE)]


# ---------------------------------------------------------------------------------------------------------------------
# The oracle on every weight form
# ---------------------------------------------------------------------------------------------------------------------
def _frame_data(x, which):
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_frame_variations_format as ubv
    if which == 'manifold':
        return t3m.MANIFOLD.frame(x).data
    if which == 'corewise':
        return x.data
    return ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x)).data


def _directions(rng, frame, which):
    if which == 'manifold':
        D, U, L, R = frame
        C = tuple(D[0].shape[:-2])
        V = tuple(rng.standard_normal(C + (U[i].shape[-2], D[i].shape[-1])) for i in range(len(D)))
        H = tuple(rng.standard_normal(C + (L[i].shape[-3], D[i].shape[-2], R[i].shape[-1])) for i in range(len(D)))
        Dd = tuple(rng.standard_normal(dd.shape) for dd in D)
        Ld = tuple(rng.standard_normal(ll.shape) for ll in L)
        return dict(variations=(V, H), core_directions=(Dd, Ld))
    B, G = frame
    return dict(core_directions=(tuple(rng.standard_normal(b.shape) for b in B),
                                 tuple(rng.standard_normal(g.shape) for g in G)))


ORACLE_CASES = [('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('apply', (1, 1)), ('entries', ())]


def _problem(seed, kind, order, C=(), W=(7,), y_sep=False):
    '''A point, a sample, y (C of 1, or C full with y_sep), a block table and the full weights by form.'''
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.backend.jets as jets
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
    F = tuple(n + 1 for n in order)
    m = len(order)
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=W) for n in SHAPE])
    elif m:
        ww = [rng.standard_normal(W + (n,)) for n in SHAPE]
        pp = [[rng.standard_normal(W + (n,)) for n in SHAPE] for _ in range(m)]
        sample = jets.affine_jet(ww, *pp)
    else:
        sample = [rng.standard_normal(W + (n,)) for n in SHAPE]
    yC = C if y_sep else (1,) * len(C)
    oneW = (1,) * len(W)
    if kind == 'probe':
        y = [rng.standard_normal(F + W + yC + (n,)) for n in SHAPE]
        full = {'entry': [0.5 + rng.random(F + W + yC + (n,)) for n in SHAPE],
                'W1': [0.5 + rng.random(F + oneW + yC + (n,)) for n in SHAPE]}
        if m:                                           # an old full-form weight with a jet axis of 1
            old = [0.5 + rng.random((1,) + F[1:] + W + yC + (n,)) for n in SHAPE]
        else:                                           # with an edge of 1
            old = [0.5 + rng.random(F + W + yC + (1,)) for n in SHAPE]
        full['struct1'] = (old, [np.broadcast_to(o, F + W + yC + (n,)).copy() for o, n in zip(old, SHAPE)])
        block = 0.5 + rng.random((len(SHAPE),) + F)
        r = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
    else:
        lead = F if kind == 'apply' else ()
        y = rng.standard_normal(lead + W + yC)
        full = {'entry': 0.5 + rng.random(lead + W + yC), 'W1': 0.5 + rng.random(lead + oneW + yC)}
        if m:
            old = 0.5 + rng.random((1,) + F[1:] + W + yC)
            full['struct1'] = (old, np.broadcast_to(old, F + W + yC).copy())
        block = 0.5 + rng.random(F) if kind == 'apply' else np.asarray(0.5 + rng.random())
        r = rng.standard_normal(lead + W + C)
    return rng, x, sample, y, block, full, r


def _weights_of(label, block, full):
    '''(block, full_old, full_new) of a weight label: none, block, full_<form>, both_<form> (block and full_<form>).
    full_new is None where the two trees take the same array; struct1 is a pair (old form, written out).'''
    if label == 'none':
        return None, None, None
    if label == 'block':
        return block, None, None
    head, form = label.split('_', 1)
    f = full[form]
    fo, fn = f if isinstance(f, tuple) else (f, None)
    return (block if head == 'both' else None), fo, fn


def oracle_rows(api, rec):
    want_all = ('f', 'g', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')
    for kind, order in ORACLE_CASES:
        for which, C, y_sep in (('manifold', (), False), ('corewise', (), False), ('uniform', (), False),
                                ('manifold', (2,), False), ('manifold', (2,), True), ('corewise', (2,), True),
                                ('uniform', (2,), True)):
            labels = ['none', 'block', 'full_entry', 'full_W1', 'both_W1', 'both_entry']
            rng0, _, _, _, _, full0, _ = _problem(23, kind, order, C, y_sep=y_sep)
            if 'struct1' in full0:
                labels.append('full_struct1')
            for wl in labels:
                case = 'oracle/%s%s/%s/C%d%s/%s' % (kind, order, which, len(C), 'sep' if y_sep else '', wl)

                def one():
                    rng, x, sample, y, block, full, r = _problem(23, kind, order, C, y_sep=y_sep)
                    b, fo, fn = _weights_of(wl, block, full)
                    frame = _frame_data(x, which)
                    oracle = api.oracle(kind, order)
                    batch = api.batch(kind, order, sample, y, b, fo, fn)
                    rec.put(case + '/data_metric', api.data_metric(batch, r))
                    if which == 'uniform':
                        batch = api.pack(kind, order, batch, max(SHAPE))
                    want = want_all
                    extra = {}
                    if which != 'uniform':
                        extra = _directions(rng, frame, which)
                        want = want_all + ('Jp', 'Jp_norm_sq', 'Kp') + (('JtJp',) if which == 'manifold' else ())
                    values, _ = oracle.query(frame, batch, want, **extra)
                    for name, value in zip(want, values):
                        rec.put('%s/full/%s' % (case, name), value)
                    (ybs,), _ = oracle.query(frame, batch, ('y_block_sumsq',))
                    rec.put(case + '/alone/y_block_sumsq', ybs)
                    (fres,), _ = oracle.query(frame, batch, ('f_resolution',))
                    rec.put(case + '/alone/f_resolution', fres)
                    sub = api.take(oracle, batch, np.array([0, 2, 5]))
                    rec.put(case + '/take/minibatch_scale', np.asarray(sub.minibatch_scale))
                    rec.put(case + '/take/y', sub.y)
                    values, _ = oracle.query(frame, sub, want, **extra)
                    for name, value in zip(want, values):
                        rec.put('%s/drawn/%s' % (case, name), value)
                guarded(rec, case, one)


def take_rows(api, rec):
    '''take with W = (3, 4): full weights with W axes (3, 4), (3, 1), (1, 4), (1, 1); the drawn data metric; the drawn
    oracle sums; and check's verdict on the batch.'''
    W = (3, 4)
    idx = np.array([0, 5, 6, 11])
    for kind, order in (('probe', ()), ('probe', (1,)), ('apply', (2,)), ('entries', ())):
        for pattern in ((3, 4), (3, 1), (1, 4), (1, 1), None):
            for with_block in (False, True):
                case = 'take/%s%s/full%s/%s' % (kind, order, 'none' if pattern is None else '%dx%d' % pattern,
                                                ('both' if pattern else 'block') if with_block else 'noblock')

                def one():
                    rng, x, sample, y, block, full, r = _problem(37, kind, order, W=W)
                    F = tuple(n + 1 for n in order)
                    if pattern is None:
                        fw = None
                    elif kind == 'probe':
                        fw = [0.5 + rng.random(F + pattern + (n,)) for n in SHAPE]
                    else:
                        fw = 0.5 + rng.random((F if kind == 'apply' else ()) + pattern)
                    b = block if with_block else None
                    oracle = api.oracle(kind, order)
                    batch = api.batch(kind, order, sample, y, b, fw)
                    rec.put(case + '/n_measurements', np.asarray(batch.n_measurements if api.form != 'old'
                                                                 else oracle.n_measurements(batch)))
                    try:
                        api.check(oracle, batch, SHAPE)
                        rec.put(case + '/check', 'ok')
                    except Exception as exc:                 # noqa: BLE001
                        rec.error(case + '/check', exc)
                    sub = api.take(oracle, batch, idx)
                    rec.put(case + '/y', sub.y)
                    rec.put(case + '/scale', np.asarray(sub.minibatch_scale))
                    rec.put(case + '/drawn_indices', sub.drawn_indices)
                    if kind == 'probe':
                        r_sub = [rng.standard_normal(F + (len(idx),) + (n,)) for n in SHAPE]
                    else:
                        r_sub = rng.standard_normal((F if kind == 'apply' else ()) + (len(idx),))
                    rec.put(case + '/drawn_metric', api.data_metric(sub, r_sub))
                    frame = _frame_data(x, 'manifold')
                    values, _ = oracle.query(frame, sub, ('f', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution'))
                    rec.put(case + '/drawn_oracle', list(values))
                guarded(rec, case, one)


def pack_rows(api, rec):
    '''pack_batch with a full weight (probe: the packed array; apply: unchanged), ragged y; N = 6 and 8.'''
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', (1,))):
        for flabel in ('entry', 'W1'):
            for N in (6, 8):
                case = 'pack/%s%s/%s/N%d' % (kind, order, flabel, N)

                def one():
                    rng, x, sample, y, block, full, r = _problem(41, kind, order)
                    batch = api.batch(kind, order, sample, y, None, full[flabel])     # the full weight alone: the
                    packed = api.pack(kind, order, batch, N)                         #   old packed weight is it
                    rec.put(case + '/sample', packed.sample)
                    rec.put(case + '/y', packed.y)
                    rec.put(case + '/full_weight', api.packed_full(packed))
                guarded(rec, case, one)


# ---------------------------------------------------------------------------------------------------------------------
# The backend optimizers on the harness's patterns
# ---------------------------------------------------------------------------------------------------------------------
def _history(stats):
    out = {}
    if 'losses' in stats:
        out['losses'] = np.asarray(stats['losses'], dtype=float)
    hist = stats.get('history')
    if hist:
        for field in ('f', 'gnorm', 'objective', 'cg_iters', 'step', 'misfit'):
            vals = [h.get(field) for h in hist if isinstance(h, dict)]
            if vals and all(isinstance(v, (int, float, np.floating, np.integer)) for v in vals):
                out['history_' + field] = np.asarray(vals, dtype=float)
        out['n_history'] = np.asarray(len(hist))
    for key in ('stop_reason', 'converged', 'n_iter', 'iterations'):
        if key in stats:
            v = stats[key]
            out[key] = str(v) if isinstance(v, (str, bool)) else np.asarray(v)
    return out


def _target(seed=0, C=()):
    import t3toolbox.tucker_tensor_train as t3
    np.random.seed(seed)
    return t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)


def _start(seed=2, C=()):
    import t3toolbox.tucker_tensor_train as t3
    np.random.seed(seed)
    return t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)


def _fit_problem(kind, order, W=30, seed=7, noise=0.05):
    '''(sample, data): plain data from the dense target by einsum (+ noise); derivative data along lines.'''
    import t3toolbox.backend.jets as jets
    rng = np.random.default_rng(seed)
    T = _dense(_target())
    if kind == 'entries':
        index = np.stack([rng.integers(0, n, size=(W,)) for n in SHAPE])
        ww = _one_hot(index)
    else:
        index = None
        ww = [rng.standard_normal((W, n)) for n in SHAPE]
    if order is None:
        if kind == 'probe':
            data = [_contract(T, ww, i) + noise * rng.standard_normal((W, n)) for i, n in enumerate(SHAPE)]
        else:
            data = _contract(T, ww, None) + noise * rng.standard_normal((W,))
        return (index if kind == 'entries' else ww), data, rng
    pp = [rng.standard_normal((W, n)) for n in SHAPE]
    base = 'probe' if kind == 'probe' else 'apply'
    data = _derivatives(T, ww, pp, base, order, rng, noise)
    sample = (index, pp) if kind == 'entries' else (ww, pp)
    return sample, data, rng


def backend_rows(api, rec):
    import t3toolbox.backend.geometry as bgeo
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.backend.jets as jets
    MAN, CW = bgeo.ManifoldGeometryOps(), bgeo.CorewiseGeometryOps()

    def run(case, fn, uniform_x0=None):
        def one():
            x, stats = fn()
            if uniform_x0 is not None:
                x = ut3.UniformTuckerTensorTrain(x[0], x[1], uniform_x0.shape, uniform_x0.masks).to_t3()
                rec.put(case + '/dense', _dense(x))
            else:
                import t3toolbox.tucker_tensor_train as t3
                rec.put(case + '/dense', _dense(t3.TuckerTensorTrain(*x)))
            rec.put(case + '/stats', _history(stats))
        guarded(rec, case, one)

    def deriv(kind, n, block, W=30):
        (s, pp), data, _ = _fit_problem(kind, n, W=W)
        base = 'probe' if kind == 'probe' else 'apply'
        main = _one_hot(s) if kind == 'entries' else s
        batch, _ = api.derivative_batch(base, n, jets.affine_jet(main, pp), data, block)
        return api.oracle(base, (n,)), batch

    x0 = _start().data
    d = len(SHAPE)
    for kind, n, blk in (('probe', 1, None), ('probe', 2, 'b'), ('apply', 2, None), ('apply', 2, 'b'),
                         ('entries', 1, None), ('entries', 1, 'b'), ('probe', 0, 'b')):
        block = None
        if blk:
            rng = np.random.default_rng(99)
            block = 0.5 + rng.random((d, n + 1) if kind == 'probe' else (n + 1,))
        case = 'opt/deriv/%s/n%d/%s' % (kind, n, 'block' if blk else 'none')
        run(case + '/newton', lambda: api.bopt.newton_cg(MAN, *deriv(kind, n, block), x0, max_newton=4))
    # a derivative fit with hessian='exact' and a trust region; corewise; gradient descent
    blk = 0.5 + np.random.default_rng(5).random((d, 2))
    run('opt/deriv/probe/n1/block/exact', lambda: api.bopt.newton_cg(MAN, *deriv('probe', 1, blk), x0, max_newton=4,
                                                                     hessian='exact', step_control='trust_region'))
    run('opt/deriv/probe/n1/block/corewise', lambda: api.bopt.newton_cg(CW, *deriv('probe', 1, blk), x0, max_newton=4))
    run('opt/deriv/apply/n1/block/gd', lambda: api.bopt.gradient_descent(
        MAN, *deriv('apply', 1, np.array([1.0, 0.5])), x0, n_iter=4))
    # a uniform derivative fit (the harness's `uniform`)
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(_start())

    def uniform_deriv():
        oracle, batch = deriv('probe', 1, blk)
        geom = bgeo.UniformManifoldGeometryOps.from_point(ux0.data, None)
        return api.bopt.newton_cg(geom, oracle, api.pack('probe', (1,), batch, ux0.N), (ux0.data[0], ux0.data[1]),
                                  max_newton=4)
    run('opt/deriv/probe/n1/block/uniform', uniform_deriv, uniform_x0=ux0)
    # plain fits with full weights (per sample; per coordinate) and both, newton, mc_sgd and adam (the default draw
    # takes the full weight), corewise
    sample, data, rng = _fit_problem('probe', None, W=40)
    rng = np.random.default_rng(17)
    per_sample = [np.broadcast_to(0.5 + rng.random((40, 1)), (40, n)).copy() for n in SHAPE]
    per_coord = [0.5 + rng.random((1, n)) for n in SHAPE]
    pblock = 0.5 + rng.random(d)
    for label, b, f in (('block', pblock, None), ('per_sample', None, per_sample), ('per_coord', None, per_coord),
                        ('both', pblock, per_coord)):
        case = 'opt/plain/probe/%s' % label
        mk = lambda b=b, f=f: (api.oracle('probe', ()), api.batch('probe', (), sample, data, b, f))
        run(case + '/newton', lambda mk=mk: api.bopt.newton_cg(MAN, *mk(), x0, max_newton=4))
        run(case + '/mc_sgd', lambda mk=mk: api.bopt.mc_sgd(MAN, *mk(), x0, np.random.default_rng(1), 10, max_iter=12,
                                                            check_every=4))
        run(case + '/adam', lambda mk=mk: api.bopt.adam(CW, *mk(), x0, np.random.default_rng(1), 10, max_iter=12))
    sa, da, _ = _fit_problem('apply', None, W=40)
    aw = 0.5 + np.random.default_rng(19).random(40)
    run('opt/plain/apply/per_sample/mc_sgd', lambda: api.bopt.mc_sgd(
        MAN, api.oracle('apply', ()), api.batch('apply', (), sa, da, None, aw), x0, np.random.default_rng(2), 8,
        max_iter=12, check_every=4))
    run('opt/plain/apply/per_sample/newton', lambda: api.bopt.newton_cg(
        MAN, api.oracle('apply', ()), api.batch('apply', (), sa, da, None, aw), x0, max_newton=4))
    # the stacked local model (shared y and separate y, a block weight): misfit, gradient, hvp(gradient)
    for y_sep in (False, True):
        case = 'opt/stacked_local_model/%s' % ('sep' if y_sep else 'shared')

        def one(y_sep=y_sep):
            rng, x, smp, y, block, full, r = _problem(51, 'probe', (1,), C=(2,), y_sep=y_sep)
            batch = api.batch('probe', (1,), smp, y, block, None)
            lm = api.bopt.local_model(MAN, api.oracle('probe', (1,)), batch, x.data)
            rec.put(case + '/misfit', lm.misfit)
            g = lm.gradient
            rec.put(case + '/gradient', g)
            rec.put(case + '/hvp', lm.hvp(g))
            rec.put(case + '/gn_quadratic', lm.gn_quadratic(g))
        guarded(rec, case, one)


# ---------------------------------------------------------------------------------------------------------------------
# The frontend: the 2026.5.0 call form (translated) and the new form with a full weight
# ---------------------------------------------------------------------------------------------------------------------
def frontend_rows(api, rec):
    import contextlib
    import io
    import warnings
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.optimizers as topt
    import t3toolbox.backend.ut3_operations as ut3o

    def run(case, fn):
        def one():
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                x, stats = fn()
            xr = x.to_t3() if isinstance(x, ut3.UniformTuckerTensorTrain) else x
            rec.put(case + '/dense', _dense(xr))
            rec.put(case + '/stats', _history(stats))
            if 'diagnostics' in stats and stats['diagnostics']:
                last = stats['diagnostics'][-1]
                for k in ('train_err', 'val_err'):
                    if k in last and last[k] is not None:
                        rec.put(case + '/' + k, np.asarray(last[k], dtype=float))
        guarded(rec, case, one)

    x0 = _start()
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
    nc = dict(max_newton=4)
    sp, dp, _ = _fit_problem('probe', None)
    for label, w in (('d', [1., 2., .5]), ('len1', [2.]), ('extra_rows', [1., 2., .5, 9.]), ('none', None)):
        run('fe/old/probe/%s' % label, lambda w=w: topt.newton_cg(t3m.MANIFOLD, 'probe', sp, dp, x0, weight=w, **nc))
    for n, label, w in ((1, 'matrix', [[1., .5], [2., .3], [.7, 1.1]]), (1, 'bare', [1., 2.]),
                        (1, 'column', [[1.], [2.], [.7]]), (1, 'row', [[1., 3.]]), (1, 'none', None),
                        (2, 'bare_d_eq_n1', [1., .5, .25]), (0, 'column', [[1.], [2.], [.5]])):
        s, dd, _ = _fit_problem('probe', n)
        run('fe/old/probe_derivatives/n%d/%s' % (n, label),
            lambda s=s, dd=dd, n=n, w=w: topt.newton_cg(t3m.MANIFOLD, 'probe_derivatives', s, dd, x0, order=n,
                                                        weight=w, **nc))
    for kind, n, w in (('apply_derivatives', 2, [1., .5, .25]), ('apply_derivatives', 1, None),
                       ('entries_derivatives', 1, [1., 2.]), ('entries_derivatives', 1, None)):
        s, dd, _ = _fit_problem(kind.split('_')[0], n)
        run('fe/old/%s/n%d/%s' % (kind, n, 'none' if w is None else 'w'),
            lambda kind=kind, s=s, dd=dd, n=n, w=w: topt.newton_cg(t3m.MANIFOLD, kind, s, dd, x0, order=n, weight=w,
                                                                   **nc))
    # the uniform layer: ragged data, and packed probe data (the old uniform layer took one array; P4-5)
    s1, d1, _ = _fit_problem('probe', 1)
    wm = [[1., .5], [2., .3], [.7, 1.1]]
    run('fe/old/uniform/probe_derivatives/ragged', lambda: topt.newton_cg(
        ut3m.UNIFORM_MANIFOLD, 'probe_derivatives', s1, d1, ux0, order=1, weight=wm, **nc))
    run('fe/old/uniform/probe_derivatives/packed', lambda: topt.newton_cg(
        ut3m.UNIFORM_MANIFOLD, 'probe_derivatives', s1, ut3o.pack_vectors(d1, ux0.N), ux0, order=1, weight=wm, **nc))
    run('fe/old/uniform/probe/packed', lambda: topt.newton_cg(
        ut3m.UNIFORM_MANIFOLD, 'probe', sp, ut3o.pack_vectors(dp, ux0.N), ux0, weight=[1., 2., .5], **nc))
    run('fe/old/uniform/probe/ragged', lambda: topt.newton_cg(
        ut3m.UNIFORM_MANIFOLD, 'probe', sp, dp, ux0, weight=[1., 2., .5], **nc))
    # validation (the display's records), stochastic, a stacked x0
    v1, vd1, _ = _fit_problem('probe', 1, seed=8)
    run('fe/old/val_verbose', lambda: topt.newton_cg(t3m.MANIFOLD, 'probe_derivatives', s1, d1, x0, order=1,
                                                     weight=[1., 2.], verbose=True, val_sample=v1, val_data=vd1,
                                                     max_newton=3))
    run('fe/old/mc_sgd/probe_d', lambda: topt.mc_sgd(t3m.MANIFOLD, 'probe', sp, dp, x0, np.random.default_rng(3), 10,
                                                     weight=[1., 2., .5], max_iter=10, check_every=5))
    sa1, da1, _ = _fit_problem('apply', 1)
    run('fe/old/adam/apply_derivatives', lambda: topt.adam(t3m.COREWISE, 'apply_derivatives', sa1, da1, x0,
                                                           np.random.default_rng(4), 10, order=1, weight=[1., .5],
                                                           max_iter=10, lr=1e-2))
    xs = _start(C=(2,))
    run('fe/old/stacked/probe', lambda: topt.newton_cg(t3m.MANIFOLD, 'probe', sp, dp, xs, weight=[1., 2., .5], **nc))
    # the new call form, frontend, with a full weight (the frontend packs a uniform batch)
    rng = np.random.default_rng(23)
    per_coord = [0.5 + rng.random((1, n)) for n in SHAPE]
    run('fe/new/probe/full_per_coord', lambda: topt.newton_cg(
        t3m.MANIFOLD, api.oracle('probe', ()), api.batch('probe', (), sp, dp, None, per_coord), x0, **nc))
    run('fe/new/uniform/probe/both', lambda: topt.newton_cg(
        ut3m.UNIFORM_MANIFOLD, api.oracle('probe', ()), api.batch('probe', (), sp, dp, np.array([1., 2., .5]),
                                                                  per_coord), ux0, **nc))
    run('fe/new/mc_sgd/probe/full_per_coord', lambda: topt.mc_sgd(
        t3m.MANIFOLD, api.oracle('probe', ()), api.batch('probe', (), sp, dp, None, per_coord), x0,
        np.random.default_rng(3), 10, max_iter=10, check_every=5))


# ---------------------------------------------------------------------------------------------------------------------
# Record and compare
# ---------------------------------------------------------------------------------------------------------------------
PARTS = (oracle_rows, take_rows, pack_rows, backend_rows, frontend_rows)


def main_record(prefix, form, only=None):
    api = _Api(form)
    rec = _Record()
    for part in PARTS:
        if only and part.__name__ not in only:
            continue
        try:
            part(api, rec)
        except Exception as exc:                              # noqa: BLE001
            rec.error(part.__name__, exc)
            traceback.print_exc()
    np.savez_compressed(prefix + '.npz', **rec.arrays)
    with open(prefix + '.json', 'w') as f:
        json.dump(rec.notes, f, indent=0, sort_keys=True)
    with open(prefix + '.errors.txt', 'w') as f:
        f.write('\n'.join(LOG) + '\n')
    print('%s: %d arrays, %d notes (%d raises; messages in %s.errors.txt)'
          % (prefix, len(rec.arrays), len(rec.notes), sum(1 for v in rec.notes.values() if v.startswith('raises')),
             prefix))


def tolerance_class(key):
    '''bitwise | rounding | optimizer: the class a key is compared in when it is not bitwise.'''
    if key.startswith('opt/') or key.startswith('fe/'):
        return 'optimizer'
    parts = key.split('/')
    if any(p.startswith('both') for p in parts):
        return 'rounding'
    if '/uniform/' in key and (key.endswith('/y_block_sumsq') or key.endswith('/f_resolution')):
        return 'rounding'
    if 'full_struct1' in parts:       # an old size-1 structural axis written out: the engine's reductions may regroup
        return 'rounding'
    return 'bitwise'


def self_test():
    cases = {'oracle/probe()/uniform/C0/block/full/y_block_sumsq': 'rounding',
             'oracle/probe()/uniform/C0/block/alone/f_resolution': 'rounding',
             'oracle/probe()/uniform/C0/block/full/f': 'bitwise',
             'oracle/probe()/manifold/C0/block/full/y_block_sumsq': 'bitwise',
             'oracle/apply(2,)/manifold/C0/both_W1/full/g/0/1': 'rounding',
             'oracle/apply(2,)/manifold/C0/full_W1/data_metric': 'bitwise',
             'opt/plain/probe/both/newton/stats/losses': 'optimizer',
             'fe/old/probe/d/dense': 'optimizer',
             'take/probe()/full3x1/noblock/y/0': 'bitwise',
             'take/probe()/full3x1/both/drawn_metric/0': 'rounding',
             'oracle/apply(2,)/manifold/C1/full_struct1/full/Jp_norm_sq': 'rounding'}
    bad = [(k, v, tolerance_class(k)) for k, v in cases.items() if tolerance_class(k) != v]
    print('self-test:', 'PASS' if not bad else 'FAIL %s' % bad)
    return not bad


def _rel(x, y):
    return float(np.linalg.norm((x - y).ravel()) / max(np.linalg.norm(y.ravel()), 1e-300))


def compare(a, b, only=None):
    za, zb = np.load(a + '.npz'), np.load(b + '.npz')
    na, nb = json.load(open(a + '.json')), json.load(open(b + '.json'))
    p45 = tuple(p for p, _ in PAIRS)                # old raises, part 4 runs (P4-5): checked by --pairs instead
    keep = lambda k: (k.startswith(only) if only else True) and not k.startswith(p45)
    ka, kb = {k for k in za.files if keep(k)}, {k for k in zb.files if keep(k)}
    bad = []
    if ka != kb:
        bad.append('array keys only in %s: %s' % (a, sorted(ka - kb)[:30]))
        bad.append('array keys only in %s: %s' % (b, sorted(kb - ka)[:30]))
    notes_a = {k: v for k, v in na.items() if keep(k)}
    notes_b = {k: v for k, v in nb.items() if keep(k)}
    for k in sorted(set(notes_a) | set(notes_b)):
        if notes_a.get(k) != notes_b.get(k):
            bad.append('note %s: %s -> %s' % (k, notes_a.get(k), notes_b.get(k)))
    counts = {'bitwise': 0, 'rounding': 0, 'optimizer-tol': 0}
    worst = {'rounding': 0.0, 'optimizer-tol': 0.0}
    for key in sorted(ka & kb):
        x, y = za[key], zb[key]
        if x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes():
            counts['bitwise'] += 1
            continue
        cls = tolerance_class(key)
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append('%s: %s %s vs %s %s' % (key, x.dtype, x.shape, y.dtype, y.shape))
            continue
        if cls == 'rounding':
            rel = _rel(x, y)
            if rel <= RTOL_ROUNDING:
                counts['rounding'] += 1
                worst['rounding'] = max(worst['rounding'], rel)
                continue
        elif cls == 'optimizer':
            integer_like = key.endswith(('n_history', 'cg_iters', 'n_iter', 'iterations'))
            if not integer_like:
                rel = _rel(x, y)
                if rel <= RTOL_OPT:
                    counts['optimizer-tol'] += 1
                    worst['optimizer-tol'] = max(worst['optimizer-tol'], rel)
                    print('optimizer, to %.1e: %s' % (rel, key))
                    continue
        bad.append('%s (%s): rel %.3e' % (key, cls, _rel(x, y) if x.shape == y.shape else float('nan')))
    print('compared %d keys: %s; worst %s; notes %d vs %d (P4-5 rows %s set aside: --pairs)'
          % (len(ka & kb), counts, worst, len(notes_a), len(notes_b), p45))
    for line in bad[:80]:
        print('MISMATCH', line)
    if len(bad) > 80:
        print('... %d more' % (len(bad) - 80))
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


PAIRS = (('fe/old/uniform/probe/packed', 'fe/old/uniform/probe/ragged'),
         ('fe/old/uniform/probe_derivatives/packed', 'fe/old/uniform/probe_derivatives/ragged'))


def pairs(prefix):
    '''Within one record: an old-form probe dataset given packed on a uniform x0 (P4-5 unpacks it) gives the ragged
    dataset's run, bitwise. On the tree before K1 the packed run raises (its data checked against N_i).'''
    z, notes = np.load(prefix + '.npz'), json.load(open(prefix + '.json'))
    ok = True
    for packed, ragged in PAIRS:
        ka = sorted(k[len(packed):] for k in z.files if k.startswith(packed + '/'))
        kb = sorted(k[len(ragged):] for k in z.files if k.startswith(ragged + '/'))
        if not ka:
            print('PAIR %s: no arrays (%s)' % (packed, notes.get(packed)))
            ok = False
            continue
        same = ka == kb and all(np.array_equal(z[packed + k], z[ragged + k]) for k in ka)
        print('PAIR %s == %s: %s' % (packed, ragged, 'bitwise' if same else 'DIFFERS'))
        ok = ok and same
    return ok


if __name__ == '__main__':
    if sys.argv[1] == '--pairs':
        sys.exit(0 if pairs(sys.argv[2]) else 1)
    if sys.argv[1] == '--self-test':
        sys.exit(0 if self_test() else 1)
    if sys.argv[1] == '--compare':
        only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
        sys.exit(0 if compare(sys.argv[2], sys.argv[3], only) else 1)
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    main_record(sys.argv[1], sys.argv[2], only)
