#!/usr/bin/env python3
"""K2 reviewer: the old checkers (jets.check_sample, jets.check_data) against K2's new ones (packing.check_vectors,
check_index, check_{probe,apply,entries}_data), case for case, on the old checkers' own tables
(tests/test_jets.py, TestCheckers, at 6229d101: :605-771), exception type included.

    PYTHONPATH=<tree> python -B k2_old_vs_new.py [--form-error TypeError] [--verbose]

Each row gives the old call and the same case in K3's ragged form for the new checkers (an entries index as a tuple
of d arrays; probe data as a sequence). The rows are classed:
  same       the old verdict, and the new is expected to equal it (ACCEPT, or the same exception type);
  form       a wrong container (a packed array where the ragged form is due, a tuple where one array is due, a list
             member where an array is due): the new checkers are expected to raise --form-error (default TypeError;
             the old ones raise ValueError) -- a deliberate change of exception type the design note must state;
  reversed   the old and the new verdicts differ by design (K3's forms): a list-of-lists index is accepted, a
             mode-leading probe y with every N_i equal is refused;
  n/a        the old row has no counterpart (the kind argument is gone from the new checkers; the entries kind's
             jet shape cannot be given to check_index).
Exit 1 on any row whose new verdict is not the expected one. Before K2 it prints the old verdicts only (a check that
the rows reproduce the test's verdicts).
"""
import sys

import numpy as np

VERBOSE = '--verbose' in sys.argv
FORM = sys.argv[sys.argv.index('--form-error') + 1] if '--form-error' in sys.argv else 'TypeError'
SHAPE = (4, 5, 6)
D = 3
JET_SHAPES = ((), (2,), (1, 2), (0,), (0, 3))


def F_of(order):
    return tuple(n + 1 for n in order)


def verdict(fn):
    try:
        fn()
        return 'ACCEPT'
    except (ValueError, TypeError) as exc:
        return type(exc).__name__
    except Exception as exc:                                  # an unclean crash is a finding in itself
        return 'CRASH:' + type(exc).__name__


def rows(jets, P):
    """(label, old thunk, new thunk or None, class, expected new verdict or None = the old one)."""
    rng = np.random.default_rng(12)
    W = (7,)
    ww = [rng.standard_normal(W + (N,)) for N in SHAPE]
    pp = [rng.standard_normal(W + (N,)) for N in SHAPE]
    index = np.stack([rng.integers(0, N, size=W) for N in SHAPE])
    line = list(jets.affine_jet(ww, pp))

    def good_sample(kind, order, W=W, sizes=None):
        if kind == 'entries':
            return np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if W else np.array([1, 2, 3])
        sizes = [F_of(order)] * D if sizes is None else sizes
        return [rng.standard_normal(tuple(s) + W + (N,)) for s, N in zip(sizes, SHAPE)]

    def good_data(kind, order, W=W):
        if kind == 'probe':
            return [np.zeros(F_of(order) + W + (N,)) for N in SHAPE]
        return np.zeros(F_of(order) + W)

    def new_data(kind, order, sample, y, C=()):
        if P is None:
            return None
        if kind == 'entries':
            return lambda: P.check_entries_data(y, tuple(sample), stack_shape=C)
        return lambda: getattr(P, 'check_%s_data' % kind)(y, sample, order, stack_shape=C)

    out = []
    # ---- check_sample: good (605)
    for kind in ('probe', 'apply', 'entries'):
        for order in (JET_SHAPES if kind != 'entries' else ((),)):
            for Wx in ((7,), (), (2, 3)):
                s = good_sample(kind, order, Wx)
                new = None if P is None else ((lambda s=s: P.check_index(tuple(s), SHAPE)) if kind == 'entries'
                                              else (lambda s=s, o=order: P.check_vectors(s, o, SHAPE)))
                out.append(('sample good %s %s W=%s' % (kind, order, Wx),
                            lambda s=s, k=kind, o=order: jets.check_sample(k, o, s, SHAPE), new, 'same', None))
    mixed = good_sample('probe', (1, 2), sizes=[(3, 2), (1, 1), (2, 3)])
    out.append(('sample good, jet sizes by mode', lambda: jets.check_sample('probe', (1, 2), mixed, SHAPE),
                P and (lambda: P.check_vectors(mixed, (1, 2), SHAPE)), 'same', None))
    out.append(('sample good, a tuple and a list of sizes', lambda: jets.check_sample('apply', (), tuple(ww), list(SHAPE)),
                P and (lambda: P.check_vectors(tuple(ww), (), list(SHAPE))), 'same', None))
    out.append(('index good int32', lambda: jets.check_sample('entries', (), index.astype(np.int32), SHAPE),
                P and (lambda: P.check_index(tuple(index.astype(np.int32)), SHAPE)), 'same', None))
    out.append(('sample good, a numpy integer in the jet shape',
                lambda: jets.check_sample('apply', (np.int64(2),), jets.affine_jet(ww, pp), SHAPE),
                P and (lambda: P.check_vectors(jets.affine_jet(ww, pp), (np.int64(2),), SHAPE)), 'same', None))
    # ---- check_sample: bad input jets (618)
    for kind in ('probe', 'apply'):
        for label, sample, order, cls in (
                ('d - 1 modes', ww[:2], (), 'same'), ('d + 1 modes', ww + ww[:1], (), 'same'),
                ('a wrong mode size', ww[:2] + [np.zeros((7, 9))], (), 'same'),
                ('a wrong W', [ww[0], np.zeros((8, 5)), ww[2]], (), 'same'),
                ('packed (d,)+W+(N,)', np.zeros((3, 7, 6)), (), 'form'),
                ('a 0-d member (a Python float)', [1.0, ww[1], ww[2]], (), 'same'),
                ('a list member', [ww[:1], ww[1], ww[2]], (), 'form'),
                ('too few axes for the jet shape', ww, (1, 2), 'same'),
                ('modes of different jet sizes read with ()', good_sample(kind, (2,), sizes=[(3,), (2,), (3,)]), (),
                 'same'),
                ('a jet axis of 0 slots', [line[0], line[1][:0], line[2]], (2,), 'same'),
                ('the old pair (ww, pp)', (ww, pp), (1,), 'same')):
            out.append(('sample bad %s: %s' % (kind, label),
                        lambda k=kind, s=sample, o=order: jets.check_sample(k, o, s, SHAPE),
                        P and (lambda s=sample, o=order: P.check_vectors(s, o, SHAPE)), cls,
                        FORM if cls == 'form' else None))
    # ---- check_sample: bad index (660)
    for label, old_index, new_index, cls, expect in (
            ('d - 1 members', index[:2], tuple(index[:2]), 'same', None),
            ('a 0-d array', np.asarray(3), np.asarray(3), 'form', FORM),
            ('a float index', index.astype(float), tuple(index.astype(float)), 'same', None),
            ('(index, pp)', (index, pp), (index, pp), 'same', 'ValueError'),
            ('a nested list', index.tolist(), index.tolist(), 'reversed', 'ACCEPT'),
            ('one (d,)+W array, the old form', index, index, 'reversed', FORM)):
        out.append(('index bad: %s' % label, lambda i=old_index: jets.check_sample('entries', (), i, SHAPE),
                    P and (lambda i=new_index: P.check_index(i, SHAPE)), cls, expect))
    out.append(('index: a jet shape given to entries', lambda: jets.check_sample('entries', (2,), index, SHAPE),
                None, 'n/a', None))
    # ---- bad kind / jet shape (669)
    out.append(('unknown kind', lambda: jets.check_sample('apply_derivatives', (), ww, SHAPE), None, 'n/a', None))
    out.append(('jet shape (-1,)', lambda: jets.check_sample('apply', (-1,), ww, SHAPE),
                P and (lambda: P.check_vectors(ww, (-1,), SHAPE)), 'same', None))
    out.append(('data: jet shape (-1,)', lambda: jets.check_data('apply', (-1,), ww, np.zeros(7)),
                P and (lambda: P.check_apply_data(np.zeros(7), ww, (-1,))), 'same', None))
    for bad in (0, 2, [1], (1.0,), (True,)):
        out.append(('jet shape %r' % (bad,), lambda b=bad: jets.check_sample('apply', b, ww, SHAPE),
                    P and (lambda b=bad: P.check_vectors(ww, b, SHAPE)), 'same', None))
        out.append(('data: jet shape %r' % (bad,), lambda b=bad: jets.check_data('apply', b, ww, np.zeros(7)),
                    P and (lambda b=bad: P.check_apply_data(np.zeros(7), ww, b)), 'same', None))
    # ---- check_data: good (679)
    for kind in ('probe', 'apply', 'entries'):
        for order in (JET_SHAPES if kind != 'entries' else ((),)):
            for Wx in ((7,), (), (2, 3)):
                s, y = good_sample(kind, order, Wx), good_data(kind, order, Wx)
                out.append(('data good %s %s W=%s' % (kind, order, Wx),
                            lambda k=kind, o=order, s=s, y=y: jets.check_data(k, o, s, y),
                            new_data(kind, order, s, y), 'same', None))
    out.append(('data good probe, a tuple', lambda: jets.check_data('probe', (), ww, tuple(good_data('probe', ()))),
                new_data('probe', (), ww, tuple(good_data('probe', ()))), 'same', None))
    mixed = good_sample('probe', (1, 2), sizes=[(3, 2), (1, 1), (2, 3)])
    out.append(('data good on the box, input jet sizes by mode',
                lambda: jets.check_data('probe', (1, 2), mixed, good_data('probe', (1, 2))),
                new_data('probe', (1, 2), mixed, good_data('probe', (1, 2))), 'same', None))
    # ---- check_data: bad (691)
    order = (2,)
    good = good_data('probe', order)
    plane = list(jets.affine_jet(ww, pp, pp))
    with_C = [np.zeros((3, 7, 2, N)) for N in SHAPE]
    for label, kind, o, s, y, C, cls in (
            ('probe d - 1 arrays', 'probe', order, line, good[:2], (), 'same'),
            ('probe mode-leading, a mode axis of 1', 'probe', order, line, np.zeros((1, 3, 7, 4)), (), 'form'),
            ('probe mode-leading, a padded edge', 'probe', order, line, np.zeros((3, 3, 7, 6)), (), 'form'),
            ('probe a wrong mode size', 'probe', order, line, good[:2] + [np.zeros((3, 7, 9))], (), 'same'),
            ('probe no jet axis', 'probe', order, line, good_data('probe', ()), (), 'same'),
            ("probe on the input's jet sizes", 'probe', order, line, [np.zeros((2, 7, N)) for N in SHAPE], (), 'same'),
            ('probe a jet axis with no jets', 'probe', (), ww, good, (), 'same'),
            ('probe a wrong W', 'probe', order, line, [np.zeros((3, 8, N)) for N in SHAPE], (), 'same'),
            ('probe C without stack_shape', 'probe', order, line, with_C, (), 'same'),
            ('probe C with stack_shape (2,)', 'probe', order, line, with_C, (2,), 'same'),
            ('probe C with stack_shape (3,)', 'probe', order, line, with_C, (3,), 'same'),
            ('apply not on the full box', 'apply', (1, 2), plane, np.zeros((2, 7)), (), 'same'),
            ('apply no jet axis', 'apply', order, line, np.zeros(7), (), 'same'),
            ('apply a jet axis with no jets', 'apply', (), ww, np.zeros((3, 7)), (), 'same'),
            ('apply a wrong W', 'apply', order, line, np.zeros((3, 8)), (), 'same'),
            ('apply given a list', 'apply', order, line, good, (), 'form'),
            ('entries a jet axis', 'entries', (), index, np.zeros((3, 7)), (), 'same')):
        new = new_data(kind, o, s, y, C)
        out.append(('data bad: %s' % label, lambda k=kind, o=o, s=s, y=y, C=C: jets.check_data(k, o, s, y, C), new,
                    cls, FORM if cls == 'form' else None))
    out.append(('data: entries given a jet shape', lambda: jets.check_data('entries', (2,), index, np.zeros(7)), None,
                'n/a', None))
    # ---- size 1 (745)
    for label, kind, y, C, cls, expect in (
            ('apply, shared by C', 'apply', np.zeros((3, 7, 1)), (2,), 'same', None),
            ('apply, per element of C', 'apply', np.zeros((3, 7, 2)), (2,), 'same', None),
            ('probe, shared by C', 'probe', [np.zeros((3, 7, 1, N)) for N in SHAPE], (2,), 'same', None),
            ('probe, mode-leading, every N_i equal', 'probe', np.zeros((D, 3, 7, 1, 4)), (2,), 'reversed', FORM),
            ('entries, shared by C', 'entries', np.zeros((7, 1)), (2,), 'same', None),
            ('apply, constant in W', 'apply', np.zeros((3, 1)), (), 'same', None),
            ('apply, per slot', 'apply', np.zeros((3, 1, 1)), (2,), 'same', None),
            ('probe, constant over the edge', 'probe', [np.zeros((3, 7, 1))] * D, (), 'same', None),
            ('probe, a jet axis of 1', 'probe', [np.zeros((1, 7, N)) for N in SHAPE], (), 'same', None),
            ('probe, modes disagreeing in C', 'probe', [np.zeros((3, 7, 1 if i else 2, N)) for i, N in enumerate(SHAPE)],
             (2,), 'same', None),
            ('entries, one number', 'entries', np.zeros((1,)), (), 'same', None)):
        s = index if kind == 'entries' else ([w[..., :4] for w in line] if 'mode-leading' in label else line)
        o = () if kind == 'entries' else (2,)
        out.append(('size 1: %s' % label, lambda k=kind, o=o, s=s, y=y, C=C: jets.check_data(k, o, s, y, C),
                    new_data(kind, o, s, y, C), cls, expect))
    # ---- the trap (647)
    yt = np.zeros((2, 7))
    out.append(('trap: apply (1,)', lambda: jets.check_data('apply', (1,), line, yt), new_data('apply', (1,), line, yt),
                'same', None))
    out.append(('trap: apply () (passes, W read as (2, 7))', lambda: jets.check_data('apply', (), line, yt),
                new_data('apply', (), line, yt), 'same', None))
    return out


def main():
    import t3toolbox.backend.jets as jets
    try:
        import t3toolbox.backend.packing as P
    except ImportError:
        P = None
        print('no t3toolbox.backend.packing on this tree: the old verdicts only')
    bad, counts = [], {}
    for label, old, new, cls, expect in rows(jets, P):
        vo = verdict(old)
        vn = verdict(new) if new is not None else None
        target = vo if expect is None else expect
        counts[cls] = counts.get(cls, 0) + 1
        ok = new is None or vn == target
        if not ok:
            bad.append('%-60s [%s] old %s, new %s, expected %s' % (label, cls, vo, vn, target))
        if VERBOSE or vo.startswith('CRASH'):
            print('%-60s [%-8s] old %-10s new %-10s' % (label, cls, vo, vn))
    print('rows by class:', counts)
    for line in bad:
        print('UNEXPECTED:', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
