#!/usr/bin/env python3
"""K2 reviewer: the rule "a size of 1 only on a stack axis" in a sixth place -- K2's public checkers -- beside the five
places reviewer 10's table already runs (the engine ragged and uniform, jets.check_data, the batch's check, the oracle's
sums-only path, the dense reference).

    PYTHONPATH=<tree> python -B k2_rule_table.py [--full-checker 'check_{kind}_full_weight'] [--form-error TypeError]
                                                  [--verbose]

Reuses r10_rule_table's cases and expected verdicts (written by hand from the plan's §2.2). For each case it runs:
  old       jets.check_data on y (as reviewer 10's table does), and the batch's check on the full weight;
  packing   packing.check_{probe,apply,entries}_data(value, sample, order, stack_shape) on y (K2), with the sample in
            the ragged form K3 will require (an entries index as tuple(index)); and, with --full-checker, the design's
            full-weight checker on the full weight (same argument order assumed; edit _call_full if not).
The block weight has no public checker (plan §12.3), so the block rows are not run here.
Then FORM rows (packing only; the old checkers accept some of these by design): a probe y given packed, a mode-leading
array (refused: the checkers take the ragged form); an apply or entries y given as a tuple (refused); an entries index
given as one (d,)+W array (refused from K2 on by the new checkers); each expected to raise --form-error (the exception
type the design picks for a wrong container; default TypeError).
Exit 1 if a packing verdict disagrees with the table, or if the old and the new column disagree on a y row.
Before K2 (no packing module) it runs the old column only, which is reviewer 10's PASS.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))
import r10_rule_table as r10  # noqa: E402

VERBOSE = '--verbose' in sys.argv
FULL = sys.argv[sys.argv.index('--full-checker') + 1] if '--full-checker' in sys.argv else None
FORM_ERROR = sys.argv[sys.argv.index('--form-error') + 1] if '--form-error' in sys.argv else 'TypeError'


def _ragged_sample(kind, sample):
    return tuple(sample) if kind == 'entries' else list(sample)


def run():
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.jets as jets
    try:
        import t3toolbox.backend.packing as packing
    except ImportError:
        packing = None
        print('no t3toolbox.backend.packing on this tree: the old column only')
    bad, n = [], 0
    for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                        ('entries', ())):
        for C in ((), (2,)):
            rng, x, sample = r10._setup(kind, order, C)
            z = r10._z_shapes(kind, order, C)
            y_good = r10._object(rng, kind, z, lambda i, s: s)
            new_sample = _ragged_sample(kind, sample)
            for label, which, change, expected in r10.cases(kind, order, C):
                if which == 'block':
                    continue
                obj = r10._object(rng, kind, z, change)
                places = {}
                if which == 'y':
                    places['old check_data'] = lambda: jets.check_data(kind, order, sample, obj, stack_shape=C)
                else:
                    places['old batch.check'] = lambda: bfit.LeastSquaresBatch(
                        kind, order, sample, y_good, full_weight=obj).check(r10.SHAPE, stack_shape=C)
                if packing is not None:
                    data_checker = getattr(packing, 'check_%s_data' % kind)
                    args = (obj, new_sample) + ((order,) if kind != 'entries' else ())
                    if which == 'y':
                        places['packing'] = lambda: data_checker(*args, stack_shape=C)
                    elif FULL:
                        full_checker = getattr(packing, FULL.format(kind=kind))
                        places['packing full'] = lambda: full_checker(*args, stack_shape=C)
                verdicts = {p: r10._verdict(fn) for p, fn in places.items()}
                n += len(verdicts)
                row = '%s%s C=%s %s: %s' % (kind, order, C, which, label)
                wrong = {p: v for p, v in verdicts.items() if v != expected}
                if wrong:
                    bad.append('%s: expected %s, got %s' % (row, expected, wrong))
                if VERBOSE:
                    print('%-62s %-10s %s' % (row, expected, verdicts))
            if packing is None:
                continue
            # the form rows
            data_checker = getattr(packing, 'check_%s_data' % kind)
            ctx = (new_sample,) + ((order,) if kind != 'entries' else ())
            forms = []
            if kind == 'probe':
                if len(set(s[-1] for s in z)) == 1 or True:
                    packed = np.stack([np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, max(r10.SHAPE) - a.shape[-1])])
                                       for a in y_good])
                    forms.append(('y packed, (d,)+F+W+C+(N,)', lambda: data_checker(packed, *ctx, stack_shape=C)))
                    eq = [a[..., :min(r10.SHAPE)] for a in y_good]            # every N_i equal: the old coincidence
                    forms.append(('y a mode-leading array, every N_i equal',
                                  lambda: data_checker(np.stack(eq), *ctx, stack_shape=C)))
            else:
                forms.append(('y a tuple', lambda: data_checker((y_good,), *ctx, stack_shape=C)))
            if kind == 'entries':
                forms.append(('index one (d,)+W array', lambda: packing.check_entries_data(
                    y_good, np.stack(new_sample), stack_shape=C)))
                forms.append(('check_index on one (d,)+W array', lambda: packing.check_index(
                    np.stack(new_sample), r10.SHAPE)))
            else:
                forms.append(('check_vectors on a packed sample', lambda: packing.check_vectors(
                    np.zeros((len(r10.SHAPE),) + np.shape(new_sample[0])), order, r10.SHAPE)))
            for label, fn in forms:
                v = r10._verdict(fn) if FORM_ERROR in ('ValueError', 'TypeError') else None
                n += 1
                row = '%s%s C=%s FORM: %s' % (kind, order, C, label)
                if v != FORM_ERROR:
                    bad.append('%s: expected %s, got %s' % (row, FORM_ERROR, v))
                if VERBOSE:
                    print('%-62s %-10s %s' % (row, FORM_ERROR, v))
    print('%d verdicts' % n)
    for line in bad:
        print('DISAGREES WITH THE TABLE:', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
