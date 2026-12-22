#!/usr/bin/env python3
"""Reviewer 10: one table of cases for the rule "a size of 1 only on a stack axis", run through every place K1 states
it, and the verdicts compared.

    PYTHONPATH=<tree> python -B r10_rule_table.py [--verbose]

The places (each an independent statement of the rule in K1's tree):
  engine    sampling_variables(...) (its `_check_y`, `_check_full_weight`, `_check_block_weight`), on a ragged
            manifold frame and on a uniform one (ragged objects, which the engine packs until K5)
  checker   jets.check_data(kind, order, sample, y, C) for y (`_check_of_type_of_z` -> `_check_against_z`)
  batch     LeastSquaresBatch.check(shape, C) (y, the full weight, the block weight)
  oracle    LeastSquaresOracle().query(frame, batch, ('y_block_sumsq',)): the sums-only path, which never reaches the
            engine (`_y_metric_y_terms` -> `_check_against_z`), ragged and uniform frames
  reference sampling_definitions.f(...), which has no C (rows with C are not run there) and does not check that the
            modes of a probe object agree (K_ARC_DECISIONS 39: not run there either)

Expected verdicts are written by hand from the plan's §2.2 (y exact but C; a full weight exact but W and C; a block
weight exact; the d arrays of a probe object agree in their size-1 stack axes; never K). Each cell records ACCEPT or
the exception type; a cell that disagrees with the table, or two places that raise different exception types on one
case, are printed. Exit 1 on a disagreement with the table.
"""
import sys

import numpy as np

SHAPE = (4, 6, 8)
W = (7, 5)
VERBOSE = '--verbose' in sys.argv


def _setup(kind, order, C, seed=0):
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.backend.jets as jets
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
    m = len(order)
    if kind == 'entries':
        sample = np.stack([rng.integers(0, n, size=W) for n in SHAPE])
    elif m:
        sample = jets.affine_jet([rng.standard_normal(W + (n,)) for n in SHAPE],
                                 *[[rng.standard_normal(W + (n,)) for n in SHAPE] for _ in range(m)])
    else:
        sample = [rng.standard_normal(W + (n,)) for n in SHAPE]
    return rng, x, sample


def _z_shapes(kind, order, C):
    F = tuple(n + 1 for n in order)
    if kind == 'probe':
        return [F + W + C + (n,) for n in SHAPE]
    return F + W + C if kind == 'apply' else W + C


def _object(rng, kind, z, change):
    '''An object of the type of z with one change applied: a function of (mode, shape) -> shape, or a mode-wise
    change for probe ('modes', fn(i, shape)), or 'drop_mode'.'''
    if kind == 'probe':
        shapes = [change(i, s) for i, s in enumerate(z)]
        if any(s is None for s in shapes):
            return [rng.random(s) + 0.5 for s in shapes if s is not None]
        return [rng.random(s) + 0.5 for s in shapes]
    return rng.random(change(None, z)) + 0.5


def _axis_set(shape, axis, value):
    s = list(shape)
    s[axis] = value
    return tuple(s)


def cases(kind, order, C):
    '''(label, which object, the change, expected 'ACCEPT' | 'ValueError' | 'TypeError', where it is defined).'''
    m = len(order)
    F = tuple(n + 1 for n in order)
    w0 = m if kind != 'entries' else 0                       # the first W axis
    c0 = w0 + len(W)                                         # the first C axis
    out = [('exact', 'y', lambda i, s: s, 'ACCEPT'),
           ('W[1] of 1', 'y', lambda i, s: _axis_set(s, w0 + 1, 1), 'ValueError'),
           ('all W of 1', 'y', lambda i, s: s[:w0] + (1,) * len(W) + s[c0:], 'ValueError'),
           ('a K axis (rank + 1, after W)', 'y', lambda i, s: s[:c0] + (2,) + s[c0:], 'ValueError'),
           ('exact', 'full', lambda i, s: s, 'ACCEPT'),
           ('W[1] of 1', 'full', lambda i, s: _axis_set(s, w0 + 1, 1), 'ACCEPT'),
           ('all W of 1', 'full', lambda i, s: s[:w0] + (1,) * len(W) + s[c0:], 'ACCEPT'),
           ('a K axis (rank + 1, after W)', 'full', lambda i, s: s[:c0] + (1,) + s[c0:], 'ValueError')]
    if C:
        out += [('C of 1', 'y', lambda i, s: _axis_set(s, c0, 1), 'ACCEPT'),
                ('no C (rank - 1)', 'y', lambda i, s: s[:c0] + s[c0 + len(C):], 'ValueError'),
                ('C of 1', 'full', lambda i, s: _axis_set(s, c0, 1), 'ACCEPT'),
                ('no C (rank - 1)', 'full', lambda i, s: s[:c0] + s[c0 + len(C):], 'ValueError')]
    if m:
        out += [('jet axis of 1', 'y', lambda i, s: _axis_set(s, 0, 1), 'ValueError'),
                ('jet axis of 1', 'full', lambda i, s: _axis_set(s, 0, 1), 'ValueError')]
    if kind == 'probe':
        out += [('edge of 1', 'y', lambda i, s: s[:-1] + (1,), 'ValueError'),
                ('edge of 1', 'full', lambda i, s: s[:-1] + (1,), 'ValueError'),
                ('d - 1 modes', 'y', lambda i, s: None if i == 2 else s, 'ValueError'),
                ('d - 1 modes', 'full', lambda i, s: None if i == 2 else s, 'ValueError'),
                ('modes disagree on W', 'full', lambda i, s: _axis_set(s, w0, 1) if i == 1 else s, 'ValueError')]
        if C:
            out += [('modes disagree on C', 'y', lambda i, s: _axis_set(s, c0, 1) if i == 1 else s, 'ValueError'),
                    ('modes disagree on C', 'full', lambda i, s: _axis_set(s, c0, 1) if i == 1 else s, 'ValueError')]
    d = len(SHAPE)
    block = ((d,) if kind == 'probe' else ()) + F
    out += [('exact', 'block', block, 'ACCEPT'),
            ('a tuple', 'block', ('tuple', block), 'TypeError')]
    if kind == 'probe':
        out += [('mode axis of 1', 'block', (1,) + F, 'ValueError')]
        if m:                                            # with no jets (d,) is the block shape itself
            out += [('(d,) only', 'block', (d,), 'ValueError'), ('F only', 'block', F, 'ValueError')]
            if F + (d,) != (d,) + F:                     # where the sizes coincide the transposed table is legal
                out += [('F transposed with d', 'block', F + (d,), 'ValueError')]
    elif kind == 'apply':
        out += [('()', 'block', (), 'ValueError'), ('F + (1,)', 'block', F + (1,), 'ValueError'),
                ('jet axis of 1', 'block', (1,) + F[1:], 'ValueError')]
    else:
        out += [('(1,)', 'block', (1,), 'ValueError')]
    return out


def _verdict(fn):
    try:
        fn()
        return 'ACCEPT'
    except (ValueError, TypeError) as exc:
        return type(exc).__name__


def run():
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.sampling_definitions as sd
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_frame_variations_format as ubv
    bad, splits, n = [], [], 0
    for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                        ('entries', ())):
        for C in ((), (2,)):
            rng, x, sample = _setup(kind, order, C)
            z = _z_shapes(kind, order, C)
            y_good = _object(rng, kind, z, lambda i, s: s)
            frames = {'ragged': t3m.MANIFOLD.frame(x).data,
                      'uniform': ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x)).data}
            for label, which, change, expected in cases(kind, order, C):
                if which == 'block':
                    if change and change[0] == 'tuple':
                        bw = tuple(np.ones(change[1])) if change[1] else (1.0,)
                    else:
                        bw = 0.5 + rng.random(change)
                    y, full = y_good, None
                else:
                    obj = _object(rng, kind, z, change)
                    y, full, bw = (obj, None, None) if which == 'y' else (y_good, obj, None)
                places = {}
                for fname, frame in frames.items():
                    places['engine/' + fname] = lambda fr=frame: sv.sampling_variables(
                        kind, fr, sample, ('f',), order=order, y=y, block_weight=bw, full_weight=full)
                    places['oracle/' + fname] = lambda fr=frame: bfit.LeastSquaresOracle().query(
                        fr, bfit.LeastSquaresBatch(kind, order, sample, y, block_weight=bw, full_weight=full),
                        ('y_block_sumsq',))
                places['batch.check'] = lambda: bfit.LeastSquaresBatch(
                    kind, order, sample, y, block_weight=bw, full_weight=full).check(SHAPE, stack_shape=C)
                if which == 'y':
                    places['check_data'] = lambda: jets.check_data(kind, order, sample, y, stack_shape=C)
                if not C and 'modes disagree' not in label:
                    places['reference'] = lambda: sd.f(kind, frames['ragged'], sample, order=order, y=y,
                                                       block_weight=bw, full_weight=full)
                verdicts = {p: _verdict(fn) for p, fn in places.items()}
                n += len(verdicts)
                row = '%s%s C=%s %s: %s' % (kind, order, C, which, label)
                wrong = {p: v for p, v in verdicts.items() if v != expected}
                if wrong:
                    bad.append('%s: expected %s, got %s' % (row, expected, wrong))
                kinds = set(verdicts.values()) - {'ACCEPT'}
                if len(kinds) > 1:
                    splits.append('%s: %s' % (row, verdicts))
                if VERBOSE:
                    print('%-60s %-10s %s' % (row, expected, verdicts))
    print('%d verdicts' % n)
    for line in bad:
        print('DISAGREES WITH THE TABLE:', line)
    for line in splits:
        print('EXCEPTION TYPES DIFFER:', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
