#!/usr/bin/env python3
"""Reviewer 10: the gaps of `r9_record.py`, recorded on the tree before K1 and compared with the tree under review.

    PYTHONPATH=<tree> python -B r10_record_ext.py OUT_PREFIX old|new          # numpy rows (about 10 s)
    PYTHONPATH=<tree> python -B r10_record_ext.py OUT_PREFIX old|new --jax    # jax rows, x64 on (about 30 s)
    python3 r10_record_ext.py --compare OLD_PREFIX NEW_PREFIX

Not a test. It reuses r9_record's adapter `_Api` (how a batch is built and a weight passed on each tree: `old` one
weight, `blocks_to_weight(b) * f`; `new` `block_weight=b`, `full_weight=f`), its `_Record` and `guarded`, so the
`new` form calls no name part 5 deletes (checked: `--check-names`). What r9 said it does not cover, and is covered
here:

- a stack of directions `K = (2,)` at the oracle (`Jp`, `Jp_norm_sq`, `JtJp`, `Kp`, `f`, `g`, `r_block_sumsq`), on a
  manifold frame and a corewise point, `C = ()` and `(2,)`;
- a uniform corewise point at the oracle (a `UniformTuckerTensorTrain`'s data, packed batch, raw directions with and
  without `K`), its `Jp`, `Jp_norm_sq`, `Kp`, `g`, `f`, `r`, and the two data sums;
- `d = 2` and `d = 4` (ragged manifold and uniform frames), probe at `()` and `(1,)`, apply at `(1,)`, entries;
- jax (x64): an eager query and a jitted one, probe `(1,)` and apply `(2,)`, each weight form; the jitted run
  compared to 1e-12 (XLA may regroup a reduction), the eager one bitwise.

Weights: none, block, full per entry, full with `W` of 1, both (block and `W`-of-1 full). Compared like r9: bitwise,
except `both` rows and the uniform layouts' `y_block_sumsq` / `f_resolution` (one reduction over the padded array) to
1e-13, and the jitted rows to 1e-12.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9_record as r9                                             # noqa: E402

RTOL_ROUNDING, RTOL_JIT = 1e-13, 1e-12
WEIGHTS = ('none', 'block', 'full_entry', 'full_W1', 'both_W1')
DELETED = ('data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight', 'prepare_derivative_data')


def _problem(seed, kind, order, shape, C=(), W=(5,), y_sep=True, xp=np):
    '''x (stacked by C), a sample, y (C full when y_sep), a block table, full weights per entry and with W of 1.'''
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.backend.jets as jets
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    d = len(shape)
    tucker = tuple(min(2, n) for n in shape)
    tt = (1,) + (2,) * (d - 1) + (1,)
    x = t3.TuckerTensorTrain.randn(shape, tucker, tt, stack_shape=C)
    F = tuple(n + 1 for n in order)
    m = len(order)
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=W) for n in shape])
    elif m:
        ww = [rng.standard_normal(W + (n,)) for n in shape]
        pp = [[rng.standard_normal(W + (n,)) for n in shape] for _ in range(m)]
        sample = jets.affine_jet(ww, *pp)
    else:
        sample = [rng.standard_normal(W + (n,)) for n in shape]
    yC = C if y_sep else (1,) * len(C)
    oneW = (1,) * len(W)
    if kind == 'probe':
        y = [rng.standard_normal(F + W + yC + (n,)) for n in shape]
        full = {'entry': [0.5 + rng.random(F + W + yC + (n,)) for n in shape],
                'W1': [0.5 + rng.random(F + oneW + yC + (n,)) for n in shape]}
        block = 0.5 + rng.random((d,) + F)
    else:
        lead = F if kind == 'apply' else ()
        y = rng.standard_normal(lead + W + yC)
        full = {'entry': 0.5 + rng.random(lead + W + yC), 'W1': 0.5 + rng.random(lead + oneW + yC)}
        block = 0.5 + rng.random(F) if kind == 'apply' else np.asarray(0.5 + rng.random())
    if xp is not np:
        conv = lambda v: [xp.asarray(a) for a in v] if isinstance(v, (list, tuple)) else xp.asarray(v)
        sample = conv(sample) if kind != 'entries' else xp.asarray(sample)
        y, block = conv(y), xp.asarray(block)
        full = {k: conv(v) for k, v in full.items()}
    return rng, x, sample, y, block, full


def _weights(label, block, full):
    if label == 'none':
        return None, None
    if label == 'block':
        return block, None
    head, form = label.split('_', 1)
    return (block if head == 'both' else None), full[form]


def _with_K(rng, arrays, K, axis):
    '''Random directions shaped like `arrays` with K inserted at `axis` (0 ragged, 1 after a supercore's d).'''
    return tuple(rng.standard_normal(a.shape[:axis] + K + a.shape[axis:]) for a in arrays)


def _manifold_directions(rng, frame, K):
    D, U, L, R = frame
    C = tuple(D[0].shape[:-2])
    V = tuple(rng.standard_normal(K + C + (U[i].shape[-2], D[i].shape[-1])) for i in range(len(D)))
    H = tuple(rng.standard_normal(K + C + (L[i].shape[-3], D[i].shape[-2], R[i].shape[-1])) for i in range(len(D)))
    return dict(variations=(V, H), core_directions=(_with_K(rng, D, K, 0), _with_K(rng, L, K, 0)))


def _query_rows(api, rec, case, frame, batch, want, extra, oracle):
    values, _ = oracle.query(frame, batch, want, **extra)
    for name, value in zip(want, values):
        rec.put('%s/%s' % (case, name), value)
    for alone in ('y_block_sumsq', 'f_resolution'):
        (value,), _ = oracle.query(frame, batch, (alone,))
        rec.put('%s/alone/%s' % (case, alone), value)


def K_rows(api, rec):
    '''A stack of directions K = (2,) at the oracle: manifold frame and corewise point, C = () and (2,).'''
    import t3toolbox.manifold as t3m
    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', (2,)), ('entries', ())):
        for which in ('manifold', 'corewise'):
            for C in ((), (2,)):
                for wl in WEIGHTS:
                    case = 'K/%s%s/%s/C%d/%s' % (kind, order, which, len(C), wl)

                    def one():
                        rng, x, sample, y, block, full = _problem(31, kind, order, (4, 5, 6), C)
                        b, f = _weights(wl, block, full)
                        batch = api.batch(kind, order, sample, y, b, f)
                        oracle = api.oracle(kind, order)
                        if which == 'manifold':
                            frame = t3m.MANIFOLD.frame(x).data
                            extra = _manifold_directions(rng, frame, (2,))
                            want = ('f', 'g', 'r', 'r_block_sumsq', 'Jp', 'Jp_norm_sq', 'JtJp', 'Kp')
                        else:
                            frame = x.data
                            extra = dict(core_directions=(_with_K(rng, frame[0], (2,), 0),
                                                          _with_K(rng, frame[1], (2,), 0)))
                            want = ('f', 'g', 'r', 'r_block_sumsq', 'Jp', 'Jp_norm_sq', 'Kp')
                        _query_rows(api, rec, case, frame, batch, want, extra, oracle)
                    r9.guarded(rec, case, one)


def ucorewise_rows(api, rec):
    '''A uniform corewise point at the oracle (the packed batch; raw directions with K = () and (2,)).'''
    import t3toolbox.uniform_tucker_tensor_train as ut3
    for kind, order in (('probe', ()), ('probe', (1,)), ('apply', (2,)), ('entries', ())):
        for C in ((), (2,)):
            for K in ((), (2,)):
                for wl in WEIGHTS:
                    case = 'ucorewise/%s%s/C%d/K%d/%s' % (kind, order, len(C), len(K), wl)

                    def one():
                        rng, x, sample, y, block, full = _problem(37, kind, order, (4, 5, 6), C)
                        b, f = _weights(wl, block, full)
                        batch = api.batch(kind, order, sample, y, b, f)
                        batch = api.pack(kind, order, batch, 6)
                        oracle = api.oracle(kind, order)
                        frame = ut3.UniformTuckerTensorTrain.from_t3(x).data
                        extra = dict(core_directions=(_with_K(rng, (frame[0],), K, 1)[0],
                                                      _with_K(rng, (frame[1],), K, 1)[0]))
                        want = ('f', 'g', 'r', 'r_block_sumsq', 'Jp', 'Jp_norm_sq', 'Kp')
                        _query_rows(api, rec, case, frame, batch, want, extra, oracle)
                    r9.guarded(rec, case, one)


def d_rows(api, rec):
    '''d = 2 and d = 4: ragged manifold and uniform manifold frames, C = ().'''
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_frame_variations_format as ubv
    for shape in ((4, 5), (3, 4, 5, 3)):
        for kind, order in (('probe', ()), ('probe', (1,)), ('apply', (1,)), ('entries', ())):
            for which in ('manifold', 'uniform'):
                for wl in WEIGHTS:
                    case = 'd%d/%s%s/%s/%s' % (len(shape), kind, order, which, wl)

                    def one():
                        rng, x, sample, y, block, full = _problem(41, kind, order, shape)
                        b, f = _weights(wl, block, full)
                        batch = api.batch(kind, order, sample, y, b, f)
                        oracle = api.oracle(kind, order)
                        rec.put(case + '/data_metric', batch.data_metric(y))
                        frame = t3m.MANIFOLD.frame(x).data
                        if which == 'uniform':
                            frame = ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x)).data
                            batch = api.pack(kind, order, batch, max(shape))
                            extra, want = {}, ('f', 'g', 'r', 'r_block_sumsq')
                        else:
                            extra = _manifold_directions(rng, frame, ())
                            want = ('f', 'g', 'r', 'r_block_sumsq', 'Jp', 'Jp_norm_sq', 'JtJp', 'Kp')
                        _query_rows(api, rec, case, frame, batch, want, extra, oracle)
                    r9.guarded(rec, case, one)


def jax_rows(api, rec):
    '''jax with x64: an eager and a jitted query on a manifold frame, each weight form.'''
    import jax
    import jax.numpy as jnp
    import t3toolbox.manifold as t3m
    for kind, order in (('probe', (1,)), ('apply', (2,)), ('entries', ())):
        for wl in WEIGHTS:
            case = 'jax/%s%s/%s' % (kind, order, wl)

            def one():
                rng, x, sample, y, block, full = _problem(43, kind, order, (4, 5, 6), xp=jnp)
                b, f = _weights(wl, block, full)
                batch = api.batch(kind, order, sample, y, b, f)
                oracle = api.oracle(kind, order)
                frame = jax.tree_util.tree_map(jnp.asarray, t3m.MANIFOLD.frame(x).data)
                extra = jax.tree_util.tree_map(jnp.asarray, _manifold_directions(rng, frame, ()))
                want = ('f', 'g', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution', 'Jp_norm_sq', 'JtJp')
                values, _ = oracle.query(frame, batch, want, **extra)
                for name, value in zip(want, values):
                    rec.put('%s/eager/%s' % (case, name), jax.tree_util.tree_map(np.asarray, value))
                jitted = jax.jit(lambda fr, bt, ex: oracle.query(fr, bt, want, **ex)[0])
                values = jitted(frame, batch, extra)
                for name, value in zip(want, values):
                    rec.put('%s/jit/%s' % (case, name), jax.tree_util.tree_map(np.asarray, value))
            r9.guarded(rec, case, one)


def tolerance(key):
    parts = key.split('/')
    if parts[0] == 'jax' and 'jit' in parts:
        return RTOL_JIT
    if any(p.startswith('both') for p in parts):
        return RTOL_ROUNDING
    if (key.startswith('ucorewise/') or '/uniform/' in key) and key.endswith(('/y_block_sumsq', '/f_resolution')):
        return RTOL_ROUNDING
    return 0.0


def compare(a, b):
    za, zb = np.load(a + '.npz'), np.load(b + '.npz')
    na, nb = json.load(open(a + '.json')), json.load(open(b + '.json'))
    bad = []
    if set(za.files) != set(zb.files):
        bad.append('keys only in old: %s' % sorted(set(za.files) - set(zb.files))[:20])
        bad.append('keys only in new: %s' % sorted(set(zb.files) - set(za.files))[:20])
    for k in sorted(set(na) | set(nb)):
        if na.get(k) != nb.get(k):
            bad.append('note %s: %s -> %s' % (k, na.get(k), nb.get(k)))
    counts, worst = {'bitwise': 0, 'tolerance': 0}, 0.0
    for key in sorted(set(za.files) & set(zb.files)):
        x, y = za[key], zb[key]
        if x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes():
            counts['bitwise'] += 1
            continue
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append('%s: %s %s vs %s %s' % (key, x.dtype, x.shape, y.dtype, y.shape))
            continue
        rel = r9._rel(x, y)
        if rel <= tolerance(key):
            counts['tolerance'] += 1
            worst = max(worst, rel)
            continue
        bad.append('%s: rel %.3e (allowed %.0e)' % (key, rel, tolerance(key)))
    print('compared %d keys: %s; worst %.2e; notes %d vs %d' % (len(set(za.files) & set(zb.files)), counts, worst,
                                                                 len(na), len(nb)))
    for line in bad[:60]:
        print('MISMATCH', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


def check_names():
    '''The `new` adapter (r9's `_Api` and this file) names none of part 5's deleted functions outside `old` branches:
    print every line that names one, with its form guard, for reading.'''
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ('r9_record.py', 'r10_record_ext.py'):
        for n, line in enumerate(open(os.path.join(here, name)), 1):
            if any(d + '(' in line for d in DELETED) and 'DELETED' not in line:
                print('%s:%d: %s' % (name, n, line.rstrip()))


def main(prefix, form, use_jax):
    if use_jax:
        import jax
        jax.config.update('jax_enable_x64', True)
    api = r9._Api(form)
    rec = r9._Record()
    parts = (jax_rows,) if use_jax else (K_rows, ucorewise_rows, d_rows)
    for part in parts:
        part(api, rec)
    np.savez_compressed(prefix + '.npz', **rec.arrays)
    with open(prefix + '.json', 'w') as f:
        json.dump(rec.notes, f, indent=0, sort_keys=True)
    with open(prefix + '.errors.txt', 'w') as f:
        f.write('\n'.join(r9.LOG) + '\n')
    print('%s: %d arrays, %d notes (%d raises; messages in %s.errors.txt)'
          % (prefix, len(rec.arrays), len(rec.notes), sum(1 for v in rec.notes.values() if v.startswith('raises')),
             prefix))


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    if sys.argv[1] == '--check-names':
        check_names()
        sys.exit(0)
    main(sys.argv[1], sys.argv[2], '--jax' in sys.argv)
