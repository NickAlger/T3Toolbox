#!/usr/bin/env python3
"""K1's battery: the weighted outputs of the library on one tree, before K1, after part 0, after part 5.

    PYTHONPATH=<tree> python -B battery.py OUT_PREFIX old      # on a `git archive` of 282b46a9 (K1's start)
    PYTHONPATH=<tree> python -B battery.py OUT_PREFIX part0    # on the tree after part 0 (the batch has kind, order;
                                                               #   one field `weight`)
    PYTHONPATH=<tree> python -B battery.py OUT_PREFIX new      # on the tree after part 5 (block_weight, full_weight)
    PYTHONPATH=<tree> python -B battery.py OUT_PREFIX part2    # on the tree after part 2 or 3 (the engine on two
                                                               #   weights; the batch still part0's one weight)
    python battery.py --compare OLD_PREFIX NEW_PREFIX [--expect part0|part2|new]

Not a test: the record of K1's gate (K1_DESIGN_NOTE.md section 7). The same script runs on every tree; only the
adapter below (`_Api`) differs, by FORM: how an oracle and a batch are made, how a batch is drawn, counted and packed,
and how a weight is passed (`old`, `part0`: a block weight through `jets.blocks_to_weight`, a full weight as it is, both
as their product; `new`: `block_weight=`, `full_weight=`). Every input is drawn from a seeded generator per case, so the
three trees see the same numbers.

Covered (a key per output, `case/name[/i...]`):
- the engine: `f`, `g`, `r_block_sumsq`, `w_tilde`, `r` and, with a direction, `Jp`, `Jp_norm_sq`, `JtJp`, `Kp`; the
  three kinds at their jet shapes; a manifold frame and a corewise point (ragged), a uniform frame; `C = ()` and
  `C = (2,)` with `y` shared (`C` of 1); the weights none, block, full (per entry), both;
- the oracle: the same outputs plus `y_block_sumsq` and `f_resolution`, on the full batch and on a drawn one (`take`
  at fixed indices), ragged manifold, ragged corewise, uniform (`pack_batch`);
- the batch: `n_measurements`, `take`'s fields, `check`'s verdict on a good and a bad batch, `pack_batch`'s fields;
- the default draw (`flat_draw`) at a fixed generator;
- the display (`make_newton_display` with a validation batch) through a short backend `newton_cg`;
- short frontend optimizer runs: `newton_cg` (ragged probe with a block weight; uniform apply), `mc_sgd` (default draw),
  `adam` (corewise), `gradient_descent`, and the old (translated) call form with a probe-derivative weight;
- one jitted query (jax, float32 by default).

Expectations (`--compare`):
- `--expect part0`: every key bitwise (dtype, shape, every bit), the optimizer paths included; the keys equal.
- `--expect new`: bitwise but for the keys listed by the note's section 7.2 (the "both" rows, the uniform
  `y_block_sumsq` and `f_resolution`, the jitted rows), which are compared to their tolerances.
- `--expect part2` (an intermediate tree, added by part 2's implementer): the engine's rows (`engine/`, and the
  dtype rows `engine_dtype/`) bitwise, but the "both" rows to rounding, their keys and notes equal; every other key
  is listed with what it became (a refusal through the oracle's bridge, or the same), not judged: those rows go through
  the batch, which is one-weight until part 4.
"""
import json
import sys
import traceback

import numpy as np

ROUNDING_TAGS = ('/both/', 'uniform/y_block_sumsq', 'uniform/f_resolution')   # kept for the record: the last two
RTOL_ROUNDING, RTOL_JAX = 1e-13, 1e-12                                        # never matched a key (decision 63)
# (part 4) the rows compared to rounding under --expect new, each with its reason: a key is in this class when it
# contains the tag (and, for the uniform sums, ends with the output's name)
ROUNDING_REASONS = {
    '/both/': 'both weights: the product of the two weights regrouped (block**2 * full**2 against (block * full)**2)',
    '/both float32': 'both weights, in float32: the product regrouped, to float32\'s precision',
    '/written_out/': 'a weight written out to z\'s shape where the old form broadcast it: the engine reduces a full '
                     'array where it reduced a broadcast one (the orchestrator\'s point 3, 2026-12-01)',
}


def rounding_reason(key):
    '''Why ``key`` is compared to rounding under --expect new, or None (bitwise).'''
    for tag, reason in ROUNDING_REASONS.items():
        if tag in key:
            return reason
    if '/uniform/' in key and (key.endswith('/y_block_sumsq') or key.endswith('/f_resolution')):
        return 'the oracle\'s own sums on the uniform layer: one reduction over the packed array (note section 3)'
    return None


# ---------------------------------------------------------------------------------------------------------------------
# The adapter: the one place the three trees differ
# ---------------------------------------------------------------------------------------------------------------------
class _Api:
    def __init__(self, form):
        assert form in ('old', 'part0', 'part2', 'new'), form
        self.form = form
        import t3toolbox.backend.fitting as bfit
        import t3toolbox.backend.jets as jets
        import t3toolbox.backend.uniform_fitting as uf
        import t3toolbox.backend.optimizers as bopt
        self.bfit, self.jets, self.uf, self.bopt = bfit, jets, uf, bopt

    def oracle(self, kind, order):
        if self.form == 'old':
            return self.bfit.LeastSquaresOracle(kind, order)
        return self.bfit.LeastSquaresOracle()

    def _weight(self, kind, order, y, block, full):
        '''old and part0: the one weight of the type of z.'''
        w = None if block is None else self.jets.blocks_to_weight(kind, order, block, y)
        if full is None:
            return w
        if w is None:
            return full
        if kind == 'probe':
            return [w[i] * full[i] for i in range(len(full))]
        return w * full

    def batch(self, kind, order, sample, y, block=None, full=None, scale=None, indices=None):
        B = self.bfit.LeastSquaresBatch
        if self.form == 'new':
            return B(kind, order, sample, y, block_weight=block, full_weight=full, minibatch_scale=scale,
                     drawn_indices=indices)
        w = self._weight(kind, order, y, block, full)
        if self.form == 'old':
            return B(sample, y, w, scale, indices)
        return B(kind, order, sample, y, weight=w, minibatch_scale=scale, drawn_indices=indices)

    def engine_weights(self, kind, order, y, block, full):
        if self.form in ('new', 'part2'):
            return dict(block_weight=block, full_weight=full)
        return dict(weight=self._weight(kind, order, y, block, full))

    def take(self, oracle, batch, indices):
        return oracle.take(batch, indices) if self.form == 'old' else batch.take(indices)

    def n_measurements(self, oracle, batch):
        return oracle.n_measurements(batch) if self.form == 'old' else batch.n_measurements

    def check(self, oracle, batch, shape, stack_shape=()):
        if self.form == 'old':
            return oracle.check_batch(batch, shape, stack_shape=stack_shape)
        return batch.check(shape, stack_shape=stack_shape)

    def pack(self, kind, order, batch, N):
        if self.form == 'old':
            return self.uf.pack_batch(kind, order, batch, N)
        return self.uf.pack_batch(batch, N)

    def flat_draw(self, oracle, batch, size):
        if self.form == 'old':
            return self.bopt.flat_draw(oracle, batch, size)
        return self.bopt.flat_draw(batch, size)

    # (part 4) the batch's data metric, its full weight, and the test harness's block-weight keyword
    def data_metric(self, batch, r):
        if self.form == 'new':
            return batch.data_metric(r)
        return self.jets.data_metric(r, batch.weight, batch.minibatch_scale)

    def full_of(self, batch):
        '''A batch made with a full weight only: that weight as the batch holds it (packed, drawn).'''
        return batch.full_weight if self.form == 'new' else batch.weight

    def harness_block(self, block):
        return dict(block_weight=block) if self.form == 'new' else dict(weight=block)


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


def _frame_data(x, which):
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_frame_variations_format as ubv
    if which == 'manifold':
        return t3m.MANIFOLD.frame(x).data
    if which == 'corewise':
        return x.data
    return ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x)).data


def _directions(rng, frame, which, K=()):
    if which == 'manifold':
        D, U, L, R = frame
        C = tuple(D[0].shape[:-2])
        V = tuple(rng.standard_normal(K + C + (U[i].shape[-2], D[i].shape[-1])) for i in range(len(D)))
        H = tuple(rng.standard_normal(K + C + (L[i].shape[-3], D[i].shape[-2], R[i].shape[-1])) for i in range(len(D)))
        Dd = tuple(rng.standard_normal(K + d.shape) for d in D)
        Ld = tuple(rng.standard_normal(K + l.shape) for l in L)
        return dict(variations=(V, H), core_directions=(Dd, Ld))
    B, G = frame
    return dict(core_directions=(tuple(rng.standard_normal(K + b.shape) for b in B),
                                 tuple(rng.standard_normal(K + g.shape) for g in G)))


SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
CASES = [('probe', ()), ('probe', (1,)), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('apply', (1, 1)),
         ('entries', ())]


def _problem(seed, kind, order, C=(), W=7):
    '''A point, its sample, its data y (shared by the stack: C of 1), a block table and a full weight (per entry).'''
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.backend.jets as jets
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
    F = tuple(n + 1 for n in order)
    m = len(order)
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=(W,)) for n in SHAPE])
    elif m:
        ww = [rng.standard_normal((W, n)) for n in SHAPE]
        pp = [[rng.standard_normal((W, n)) for n in SHAPE] for _ in range(m)]
        sample = jets.affine_jet(ww, *pp)
    else:
        sample = [rng.standard_normal((W, n)) for n in SHAPE]
    ones_C = (1,) * len(C)
    if kind == 'probe':
        y = [rng.standard_normal(F + (W,) + ones_C + (n,)) for n in SHAPE]
        full = [0.5 + rng.random(F + (W,) + ones_C + (n,)) for n in SHAPE]
        block = 0.5 + rng.random((len(SHAPE),) + F)
    else:
        y = rng.standard_normal(F + (W,) + ones_C)
        full = 0.5 + rng.random(F + (W,) + ones_C)
        block = 0.5 + rng.random(F) if F else np.asarray(0.5 + rng.random())
    return rng, x, sample, y, block, full


WEIGHTS = ('none', 'block', 'full', 'both')


def _weights(label, block, full):
    return dict(none=(None, None), block=(block, None), full=(None, full), both=(block, full))[label]


def engine_rows(api, rec):
    import t3toolbox.backend.sampling_variables as sv
    for kind, order in CASES:
        for which in ('manifold', 'corewise', 'uniform'):
            for C in ((), (2,)):
                if which == 'uniform' and C:
                    continue
                for wl in WEIGHTS:
                    case = 'engine/%s%s/%s/C%d/%s' % (kind, order, which, len(C), wl)
                    try:
                        rng, x, sample, y, block, full = _problem(11, kind, order, C)
                        if C:                                   # the full weight per element of C is not shared
                            pass
                        frame = _frame_data(x, which)
                        b, f = _weights(wl, block, full)
                        kw = api.engine_weights(kind, order, y, b, f)
                        want = ('r', 'f', 'g', 'r_block_sumsq', 'w_tilde')
                        args = dict(order=order, y=y, **kw)
                        if which != 'uniform':
                            args.update(_directions(rng, frame, which))
                            want = want + ('Jp', 'Jp_norm_sq', 'Kp') + (('JtJp',) if which == 'manifold' else ())
                        out = sv.sampling_variables(kind, frame, sample, want, **args)
                        for name, value in zip(want, out):
                            rec.put('%s/%s' % (case, name), value)
                    except Exception as exc:
                        rec.error(case, exc)


def engine_dtype_rows(api, rec):
    '''The result dtype with a weight of lower precision than the data (K1 part 2's prose review, finding 1): the
    lowest floating precision of the data and every weight given. Probe at (1,) on a manifold frame, ragged.'''
    import t3toolbox.backend.sampling_variables as sv
    f32 = lambda v: [np.asarray(a, np.float32) for a in v] if isinstance(v, list) else np.asarray(v, np.float32)
    for label, which, data32 in (('block float32, data float64', ('block32', None), False),
                                 ('full float32, data float64', (None, 'full32'), False),
                                 ('data float32, block float64', ('block', None), True),
                                 ('both float32, data float64', ('block32', 'full32'), False)):
        case = 'engine_dtype/%s' % label
        try:
            rng, x, sample, y, block, full = _problem(13, 'probe', (1,))
            frame = _frame_data(x, 'manifold')
            pick = {'block': block, 'block32': f32(block), 'full': full, 'full32': f32(full), None: None}
            b, f = pick[which[0]], pick[which[1]]
            if data32:
                frame = tuple(tuple(np.asarray(c, np.float32) for c in store) for store in frame)
                sample, y = f32(list(sample)), f32(y)
            kw = api.engine_weights('probe', (1,), y, b, f)
            out = sv.sampling_variables('probe', frame, sample, ('f', 'r', 'w_tilde', 'g'), order=(1,), y=y, **kw)
            for name, value in zip(('f', 'r', 'w_tilde', 'g'), out):
                rec.put('%s/%s' % (case, name), value)
        except Exception as exc:
            rec.error(case, exc)


def oracle_rows(api, rec):
    want_all = ('f', 'g', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')
    for kind, order in CASES:
        for which in ('manifold', 'corewise', 'uniform'):
            for C in ((), (2,)):
                if which == 'uniform' and C:
                    continue
                for wl in WEIGHTS:
                    case = 'oracle/%s%s/%s/C%d/%s' % (kind, order, which, len(C), wl)
                    try:
                        rng, x, sample, y, block, full = _problem(23, kind, order, C)
                        frame = _frame_data(x, which)
                        b, f = _weights(wl, block, full)
                        oracle = api.oracle(kind, order)
                        batch = api.batch(kind, order, sample, y, b, f)
                        rec.put(case + '/n_measurements', np.asarray(api.n_measurements(oracle, batch)))
                        if which == 'uniform':
                            batch = api.pack(kind, order, batch, max(SHAPE))
                            rec.put(case + '/packed_sample', batch.sample)
                            if wl == 'full':                     # (part 4) pack_batch of a full weight
                                rec.put(case + '/packed_full_weight', api.full_of(batch))
                        want = want_all
                        extra = {}
                        if which != 'uniform':
                            d = _directions(rng, frame, which)
                            extra = dict(d)
                            want = want_all + ('Jp', 'Jp_norm_sq', 'Kp') + (('JtJp',) if which == 'manifold' else ())
                        values, held = oracle.query(frame, batch, want, **extra)
                        for name, value in zip(want, values):
                            rec.put('%s/full/%s' % (case, name), value)
                        idx = np.array([0, 2, 5])
                        sub = api.take(oracle, batch, idx)
                        rec.put(case + '/take/minibatch_scale', np.asarray(sub.minibatch_scale))
                        rec.put(case + '/take/y', sub.y)
                        if wl == 'full':                         # (part 4) take of a full weight
                            rec.put(case + '/take/full_weight', api.full_of(sub))
                        if which == 'manifold':                  # (part 4) the batch's data metric, full and drawn
                            r = [rng.standard_normal(np.shape(a)) for a in y] if kind == 'probe' else \
                                rng.standard_normal(np.shape(y))
                            r = [np.broadcast_to(a, np.shape(a)[:-1 - len(C)] + C + np.shape(a)[-1:]) if C else a
                                 for a in r] if kind == 'probe' else r
                            if C and kind != 'probe':
                                r = np.broadcast_to(r, np.shape(r)[:-len(C)] + C)
                            rec.put(case + '/data_metric/full', api.data_metric(batch, r))
                            r_sub = api.take(oracle, api.batch(kind, order, sample, r), idx).y
                            rec.put(case + '/data_metric/drawn', api.data_metric(sub, r_sub))
                        values, _ = oracle.query(frame, sub, want, **extra)
                        for name, value in zip(want, values):
                            rec.put('%s/drawn/%s' % (case, name), value)
                    except Exception as exc:
                        rec.error(case, exc)


def batch_rows(api, rec):
    for kind, order in CASES:
        case = 'batch/%s%s' % (kind, order)
        rng, x, sample, y, block, full = _problem(31, kind, order)
        oracle = api.oracle(kind, order)
        good = api.batch(kind, order, sample, y, block, None)
        try:
            api.check(oracle, good, SHAPE)
            rec.put(case + '/check_good', 'ok')
        except Exception as exc:
            rec.error(case + '/check_good', exc)
        bad_y = [a[..., :-1] for a in y] if kind == 'probe' else y[..., :-1]
        try:
            api.check(oracle, api.batch(kind, order, sample, bad_y), SHAPE)
            rec.put(case + '/check_bad', 'ok')
        except Exception as exc:
            rec.error(case + '/check_bad', exc)
        if kind != 'entries':
            packed = api.pack(kind, order, good, 7)
            rec.put(case + '/pack/sample', packed.sample)
            rec.put(case + '/pack/y', packed.y)
        draw = api.flat_draw(oracle, good, 3)
        drawn = draw(np.random.default_rng(5))
        rec.put(case + '/draw/indices', drawn.drawn_indices)
        rec.put(case + '/draw/scale', np.asarray(drawn.minibatch_scale))
        rec.put(case + '/draw/y', drawn.y)


def display_rows(api, rec):
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.backend.optimizer_display as bdisp
    from t3toolbox.backend.geometry import ManifoldGeometryOps
    np.random.seed(0)
    target = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
    rng = np.random.default_rng(3)
    ww, wv = ([rng.standard_normal((W, N)) for N in target.shape] for W in (60, 20))
    oracle = api.oracle('probe', ())
    block = 0.5 + rng.random(3)
    batch = api.batch('probe', (), ww, list(target.probe(ww)), block)
    val = api.batch('probe', (), wv, list(target.probe(wv)), block)
    cb, records = bdisp.make_newton_display(oracle, batch, val, print_fn=None)
    np.random.seed(1)
    x0 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1)).data
    x, stats = api.bopt.newton_cg(ManifoldGeometryOps(), oracle, batch, x0, max_newton=4, callback=cb)
    for i, r in enumerate(records):
        rec.put('display/%d/train_err' % i, r['train_err'])
        rec.put('display/%d/val_err' % i, r['val_err'])
    rec.put('display/x', x)


def _history(stats):
    out = {}
    for key in ('losses',):
        if key in stats:
            out[key] = np.asarray(stats[key], dtype=float)
    hist = stats.get('history')
    if hist:
        for field in ('f', 'gnorm', 'objective', 'cg_iters', 'step'):
            vals = [h.get(field) for h in hist if isinstance(h, dict)]
            if vals and all(isinstance(v, (int, float, np.floating, np.integer)) for v in vals):
                out['history_' + field] = np.asarray(vals, dtype=float)
        out['n_history'] = np.asarray(len(hist))
    for key in ('stop_reason', 'converged'):
        if key in stats:
            out[key] = str(stats[key])
    return out


def optimizer_rows(api, rec):
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.optimizers as topt
    import t3toolbox.backend.jets as jets

    def run(case, fn):
        try:
            x, stats = fn()
            rec.put(case + '/dense', x.to_dense() if not isinstance(x, ut3.UniformTuckerTensorTrain)
                    else x.to_t3().to_dense())
            rec.put(case + '/stats', _history(stats))
        except Exception as exc:
            rec.error(case, exc)
            traceback.print_exc()

    np.random.seed(0)
    target = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
    rng = np.random.default_rng(7)
    ww = [rng.standard_normal((40, n)) for n in SHAPE]
    np.random.seed(2)
    x0 = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
    block = 0.5 + rng.random(3)
    probe = api.batch('probe', (), ww, list(target.probe(ww)), block)
    apply_ = api.batch('apply', (), ww, np.asarray(target.apply(ww)))
    run('opt/newton_probe_block', lambda: topt.newton_cg(t3m.MANIFOLD, api.oracle('probe', ()), probe, x0,
                                                           max_newton=5))
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
    run('opt/newton_uniform_apply', lambda: topt.newton_cg(ut3m.UNIFORM_MANIFOLD, api.oracle('apply', ()), apply_,
                                                             ux0, max_newton=5))
    run('opt/mc_sgd_probe_block', lambda: topt.mc_sgd(t3m.MANIFOLD, api.oracle('probe', ()), probe, x0,
                                                       np.random.default_rng(1), 10, max_iter=30, check_every=5))
    run('opt/adam_apply', lambda: topt.adam(t3m.COREWISE, api.oracle('apply', ()), apply_, x0,
                                            np.random.default_rng(1), 10, max_iter=30))
    run('opt/gd_probe_block', lambda: topt.gradient_descent(t3m.MANIFOLD, api.oracle('probe', ()), probe, x0,
                                                            n_iter=5))
    wv = [rng.standard_normal((15, n)) for n in SHAPE]
    val = api.batch('probe', (), wv, list(target.probe(wv)), block)
    run('opt/newton_probe_val', lambda: topt.newton_cg(t3m.MANIFOLD, api.oracle('probe', ()), probe, x0, max_newton=3,
                                                       val_batch=val))
    po = api.oracle('probe', ())
    user_draw = lambda g: api.take(po, probe, g.choice(40, size=10, replace=False))
    run('opt/mc_sgd_user_draw', lambda: topt.mc_sgd(t3m.MANIFOLD, po, probe, x0, np.random.default_rng(1), 10,
                                                    draw=user_draw, max_iter=20, check_every=5))
    run('opt/mc_sgd_user_draw_uniform', lambda: topt.mc_sgd(ut3m.UNIFORM_MANIFOLD, po, probe, ux0,
                                                            np.random.default_rng(1), 10, draw=user_draw,
                                                            max_iter=20, check_every=5))
    # the old call form (translated): probe derivatives with a per-(mode, order) weight, and plain probe per mode
    pp = [rng.standard_normal((40, n)) for n in SHAPE]
    data = [np.stack([a, b]) for a, b in zip(target.probe(ww), target.probe(pp))]   # any derivative-shaped data
    wmat = 0.5 + rng.random((3, 2))
    run('opt/old_form_probe_derivatives', lambda: topt.newton_cg(t3m.MANIFOLD, 'probe_derivatives', (ww, pp), data,
                                                                  x0, order=1, weight=wmat, max_newton=4))
    run('opt/old_form_probe', lambda: topt.newton_cg(t3m.MANIFOLD, 'probe', ww, list(target.probe(ww)), x0,
                                                     weight=block, max_newton=4))
    # (part 4) the old call form for apply and entries derivatives with weights, and a packed probe dataset on a
    # uniform x0 (2026.5.0 ran it; the branch refused it from P16, 282b46a9 included; the translation unpacks it
    # first, P4-5: the released run restored)
    adata = np.stack([np.asarray(target.apply(ww)), np.asarray(target.apply(pp))])
    run('opt/old_form_apply_derivatives', lambda: topt.newton_cg(t3m.MANIFOLD, 'apply_derivatives', (ww, pp), adata,
                                                                  x0, order=1, weight=[1.0, 0.4], max_newton=4))
    index = np.stack([rng.integers(0, n, size=40) for n in SHAPE])
    edata = np.stack([np.asarray(target.entries(index)), rng.standard_normal(40)])
    run('opt/old_form_entries_derivatives', lambda: topt.newton_cg(t3m.MANIFOLD, 'entries_derivatives', (index, pp),
                                                                    edata, x0, order=1, weight=[0.7, 1.3],
                                                                    max_newton=4))
    from t3toolbox.backend.ut3_operations import pack_vectors
    packed = pack_vectors(list(target.probe(ww)), int(np.shape(ux0.data[0])[-1]))
    run('opt/old_form_probe_packed_uniform', lambda: topt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', ww, packed, ux0,
                                                                    weight=block, max_newton=4))
    run('opt/old_form_probe_ragged_uniform', lambda: topt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', ww,
                                                                    list(target.probe(ww)), ux0, weight=block,
                                                                    max_newton=4))


def harness_rows(api, rec):
    '''(part 4) Short backend ``newton_cg`` runs of the test harness's fit patterns (``tests/_fits.py`` of the tree):
    derivative fits of the three kinds with no weight and with a block weight, a uniform derivative fit, the objective
    of a stacked fit whose data are shared by the stack; and batches built here with a full weight per sample (the
    same written-out array on every tree) and with both weights.'''
    import os
    import t3toolbox
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    from t3toolbox.backend.geometry import ManifoldGeometryOps
    tests = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(t3toolbox.__file__))), 'tests')
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import _fits as F
    import _derivative_data as dd
    geom, n, W = ManifoldGeometryOps(), 2, 20
    for kind in ('probe', 'apply', 'entries'):
        for wl in ('none', 'block'):
            case = 'harness/derivative_fit/%s/%s' % (kind, wl)
            try:
                rng = np.random.default_rng(51)
                np.random.seed(51)
                target = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
                x0 = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
                first = (np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if kind == 'entries'
                         else [rng.standard_normal((W, N)) for N in SHAPE])
                pp = [rng.standard_normal((W, N)) for N in SHAPE]
                data = dd.forward(target, kind, first, pp, n)
                block = (0.5 + rng.random((len(SHAPE), n + 1)) if kind == 'probe' else 0.5 + rng.random(n + 1))
                fit = F.derivative_fit(geom, kind, n, first, pp, data, shape=SHAPE,
                                       **(api.harness_block(block) if wl == 'block' else {}))
                x, stats = fit.newton_cg(x0.data, max_newton=4)
                rec.put(case + '/dense', t3.TuckerTensorTrain(*x).to_dense())     # gauge-free (the cores are not)
                rec.put(case + '/stats', _history(stats))
                if kind == 'probe':
                    ux = ut3.UniformTuckerTensorTrain.from_t3(x0)
                    ufit, start = F.uniform(fit, ux)
                    x, stats = ufit.newton_cg(start, max_newton=4)
                    rec.put(case + '/uniform/x', x)
                    rec.put(case + '/uniform/stats', _history(stats))
                    xs = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=(2,))
                    rec.put(case + '/shared_over_C2/objective', F.shared_over(fit, (2,)).objective(xs.data))
            except Exception as exc:
                rec.error(case, exc)
                traceback.print_exc()
    for kind, order in (('probe', (1,)), ('apply', (2,)), ('entries', ())):
        for wl in ('full_per_sample', 'both'):
            case = 'harness/batch/%s%s/%s' % (kind, order, wl)
            try:
                rng, x, sample, y, block, _ = _problem(61, kind, order, W=12)
                m = len(order)
                per_sample = 0.5 + rng.random(12)                  # one value per sample, written out
                shapes = [np.shape(a) for a in y] if kind == 'probe' else [np.shape(y)]
                full = [np.array(np.broadcast_to(per_sample.reshape((1,) * m + (12,) + (1,) * (len(s) - m - 1)), s))
                        for s in shapes]
                full = full if kind == 'probe' else full[0]
                oracle = api.oracle(kind, order)
                batch = api.batch(kind, order, sample, y, block if wl == 'both' else None, full)
                np.random.seed(62)
                x0 = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT).data
                xo, stats = api.bopt.newton_cg(geom, oracle, batch, x0, max_newton=4)
                rec.put(case + '/dense', t3.TuckerTensorTrain(*xo).to_dense())
                rec.put(case + '/stats', _history(stats))
            except Exception as exc:
                rec.error(case, exc)
                traceback.print_exc()


def jit_rows(api, rec):
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        rec.put('jit', 'no jax')
        return
    rng, x, sample, y, block, full = _problem(41, 'probe', (1,))
    frame = _frame_data(x, 'manifold')
    to_j = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    oracle = api.oracle('probe', (1,))
    batch = to_j(api.batch('probe', (1,), sample, y, block, None))
    frame = to_j(frame)

    @jax.jit
    def q(frame, batch):
        (f, g), _ = oracle.query(frame, batch, ('f', 'g'))
        return f, g
    rec.put('jit/probe(1,)/block', q(frame, batch))


def main_record(prefix, form):
    api = _Api(form)
    rec = _Record()
    for part in (engine_rows, engine_dtype_rows, oracle_rows, batch_rows, display_rows, optimizer_rows, harness_rows,
                 jit_rows):
        try:                                            # an intermediate tree may refuse a whole part (part2:
            part(api, rec)                              # the display's probe block weight, through the bridge)
        except Exception as exc:
            rec.error(part.__name__, exc)
    np.savez_compressed(prefix + '.npz', **rec.arrays)
    with open(prefix + '.json', 'w') as f:
        json.dump(rec.notes, f, indent=0, sort_keys=True)
    print('%s: %d arrays, %d notes (%d raises)' % (prefix, len(rec.arrays), len(rec.notes),
                                                   sum(1 for v in rec.notes.values() if v.startswith('raises'))))


def compare_part2(a, b):
    '''The engine's rows bitwise (the "both" rows to rounding), keys and notes equal; every other key listed.'''
    za, zb = np.load(a + '.npz'), np.load(b + '.npz')
    na, nb = json.load(open(a + '.json')), json.load(open(b + '.json'))
    engine = lambda k: k.startswith('engine/') or k.startswith('engine_dtype/')
    bad, counts = [], dict(bitwise=0, rounding=0)
    ka, kb = {k for k in za.files if engine(k)}, {k for k in zb.files if engine(k)}
    if ka != kb:
        bad.append('engine array keys differ: %s / %s' % (sorted(ka - kb)[:10], sorted(kb - ka)[:10]))
    ea, eb = {k: v for k, v in na.items() if engine(k)}, {k: v for k, v in nb.items() if engine(k)}
    if ea != eb:
        bad.append('engine notes differ: %s' % [(k, ea.get(k), eb.get(k)) for k in sorted(set(ea) | set(eb))
                                                 if ea.get(k) != eb.get(k)][:10])
    for key in sorted(ka & kb):
        x, y = za[key], zb[key]
        if x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes():
            counts['bitwise'] += 1
            continue
        both = '/both/' in key or '/both float32' in key        # the regrouped product; float32 to its precision
        if both and x.dtype == y.dtype and x.shape == y.shape:
            rel = float(np.linalg.norm((x - y).ravel()) / max(np.linalg.norm(y.ravel()), 1e-300))
            if rel <= (RTOL_ROUNDING if x.dtype == np.float64 else 1e-6):
                counts['rounding'] += 1
                continue
        bad.append('%s: %s %s vs %s %s' % (key, x.dtype, x.shape, y.dtype, y.shape))
    print('engine rows: %d keys compared: %s; %d engine notes, equal: %s' % (len(ka & kb), counts, len(ea), ea == eb))
    other_a = {k for k in set(za.files) | set(na) if not engine(k)}
    other_b = {k for k in set(zb.files) | set(nb) if not engine(k)}
    same, changed = 0, []
    for key in sorted(other_a | other_b):
        va = na.get(key) if key in na else (za[key] if key in za.files else None)
        vb = nb.get(key) if key in nb else (zb[key] if key in zb.files else None)
        if isinstance(va, np.ndarray) and isinstance(vb, np.ndarray) and va.dtype == vb.dtype and \
                va.shape == vb.shape and va.tobytes() == vb.tobytes():
            same += 1
        elif isinstance(va, str) and va == vb:
            same += 1
        else:
            changed.append(key)
    # a changed row is listed by its case (the prefix before the output name), with what it became
    cases = {}
    for key in changed:
        prefix = key if key in nb else key.rsplit('/', 1)[0]
        while prefix and prefix not in nb and '/' in prefix:
            prefix = prefix.rsplit('/', 1)[0]
        cases.setdefault(prefix, nb.get(prefix, 'differs (arrays)'))
    print('other rows: %d keys the same, %d changed, in %d cases:' % (same, len(changed), len(cases)))
    for prefix in sorted(cases):
        print('  CHANGED %s -> %s' % (prefix, cases[prefix]))
    for line in bad[:50]:
        print('MISMATCH', line)
    print('RESULT (engine rows):', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


# (part 4) rows whose change is the point, under --expect new: listed with what each tree recorded, never judged
EXPECTED_CHANGES = {
    'opt/old_form_probe_packed_uniform': 'P4-5: the branch refused a packed probe dataset on a uniform x0 from P16 '
                                         '(282b46a9 included; 2026.5.0 ran it); the '
                                         'translation unpacks it first (its run must be the ragged one, '
                                         'opt/old_form_probe_ragged_uniform, bitwise: checked below)',
}


def compare(a, b, expect):
    if expect == 'part2':
        return compare_part2(a, b)
    za, zb = np.load(a + '.npz'), np.load(b + '.npz')
    na, nb = json.load(open(a + '.json')), json.load(open(b + '.json'))
    bad = []
    if expect == 'new':
        for prefix, reason in EXPECTED_CHANGES.items():
            ina = sorted(k for k in set(za.files) | set(na) if k.startswith(prefix))
            inb = sorted(k for k in set(zb.files) | set(nb) if k.startswith(prefix))
            print('EXPECTED CHANGE %s (%s): %s: %s; %s: %d keys' % (prefix, reason, a, [na.get(k, 'array') for k in ina],
                                                                   b, len(inb)))
            twin = prefix.replace('_packed_', '_ragged_')
            for k in inb:
                t = twin + k[len(prefix):]
                same = (k in zb.files and t in zb.files and zb[k].tobytes() == zb[t].tobytes()
                        and zb[k].shape == zb[t].shape) or (k in nb and nb.get(t) == nb[k])
                if not same:
                    bad.append('%s is not its ragged twin %s bitwise' % (k, t))
            za_files = [k for k in za.files if not k.startswith(prefix)]
            zb_files = [k for k in zb.files if not k.startswith(prefix)]
            na = {k: v for k, v in na.items() if not k.startswith(prefix)}
            nb = {k: v for k, v in nb.items() if not k.startswith(prefix)}
    else:
        za_files, zb_files = list(za.files), list(zb.files)
    if set(za_files) != set(zb_files):
        bad.append('array keys differ: only in %s %s; only in %s %s' % (a, sorted(set(za_files) - set(zb_files))[:20],
                                                                        b, sorted(set(zb_files) - set(za_files))[:20]))
    if na != nb:
        diff = sorted(k for k in set(na) | set(nb) if na.get(k) != nb.get(k))
        bad.append('notes differ at %d keys, e.g. %s' % (len(diff), [(k, na.get(k), nb.get(k)) for k in diff[:10]]))
    counts = dict(bitwise=0, rounding=0, jax=0)
    by_class = {}                                       # (class, the row's family) -> count, for the handover
    for key in sorted(set(za_files) & set(zb_files)):
        x, y = za[key], zb[key]
        family = key.split('/')[0]
        if x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes():
            counts['bitwise'] += 1
            cls = 'bitwise' if not (expect == 'new' and rounding_reason(key)) else 'bitwise, in a rounding class'
            by_class[(cls, family)] = by_class.get((cls, family), 0) + 1
            continue
        if expect == 'new':
            tol = RTOL_JAX if key.startswith('jit') else (RTOL_ROUNDING if rounding_reason(key) else None)
            if tol is not None and x.shape == y.shape:
                rel = float(np.linalg.norm((x - y).ravel()) / max(np.linalg.norm(y.ravel()), 1e-300))
                if tol == RTOL_ROUNDING and x.dtype == np.float32:
                    tol = 1e-6                                  # float32 to its precision (as compare_part2)
                if rel <= tol:
                    counts['rounding' if tol != RTOL_JAX else 'jax'] += 1
                    cls = 'jax' if tol == RTOL_JAX else 'rounding: ' + rounding_reason(key)[:40]
                    cls += ' (float32)' if x.dtype == np.float32 else ''
                    by_class[(cls, family)] = by_class.get((cls, family), 0) + 1
                    continue
        bad.append('%s: %s %s vs %s %s' % (key, x.dtype, x.shape, y.dtype, y.shape))
    print('compared %d keys: %s; %d notes equal: %s' % (len(set(za_files) & set(zb_files)), counts, len(na), na == nb))
    for (cls, family), count in sorted(by_class.items()):
        print('  %-60s %-12s %d' % (cls, family, count))
    for line in bad[:50]:
        print('MISMATCH', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        expect = sys.argv[sys.argv.index('--expect') + 1] if '--expect' in sys.argv else 'part0'
        sys.exit(0 if compare(sys.argv[2], sys.argv[3], expect) else 1)
    main_record(sys.argv[1], sys.argv[2])
