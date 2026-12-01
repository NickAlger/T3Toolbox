#!/usr/bin/env python3
"""K2: the rule table of K1's tenth reviewer (k1/reviewer_tools/r10_rule_table.py), run through a sixth place, the
public checkers of `backend/packing.py` (y -> check_<kind>_data; the full weight -> check_<kind>_full_weight; the
block weight has no public checker and its rows are skipped), and compared with the engine on a ragged frame and with
the table's expected verdicts.

    PYTHONPATH=<tree with packing.py> python -B rule_table_packing.py [--verbose]

The sample is given ragged (the entries index as tuple(index)), as the new checkers require.
"""
import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('r10', HERE.parent / 'k1/reviewer_tools/r10_rule_table.py')
r10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r10)


def run(verbose=False):
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.manifold as t3m
    bad, n = [], 0
    for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                        ('entries', ())):
        for C in ((), (2,)):
            rng, x, sample = r10._setup(kind, order, C)
            ragged_sample = tuple(sample) if kind == 'entries' else sample
            z = r10._z_shapes(kind, order, C)
            y_good = r10._object(rng, kind, z, lambda i, s: s)
            frame = t3m.MANIFOLD.frame(x).data
            for label, which, change, expected in r10.cases(kind, order, C):
                if which == 'block':
                    continue
                obj = r10._object(rng, kind, z, change)
                y, full = (obj, None) if which == 'y' else (y_good, obj)
                if which == 'y':
                    fn = {'probe': lambda: packing.check_probe_data(y, ragged_sample, order, C),
                          'apply': lambda: packing.check_apply_data(y, ragged_sample, order, C),
                          'entries': lambda: packing.check_entries_data(y, ragged_sample, C)}[kind]
                else:
                    fn = {'probe': lambda: packing.check_probe_full_weight(full, ragged_sample, order, C),
                          'apply': lambda: packing.check_apply_full_weight(full, ragged_sample, order, C),
                          'entries': lambda: packing.check_entries_full_weight(full, ragged_sample, C)}[kind]
                verdicts = {'packing': r10._verdict(fn),
                            'engine/ragged': r10._verdict(lambda: sv.sampling_variables(
                                kind, frame, sample, ('f',), order=order, y=y, full_weight=full))}
                n += 1
                row = '%s%s C=%s %s: %s' % (kind, order, C, which, label)
                if verbose:
                    print('%-60s %-10s %s' % (row, expected, verdicts))
                if any(v != expected for v in verdicts.values()):
                    bad.append('%s: expected %s, got %s' % (row, expected, verdicts))
    print('%d cases, each through packing and the engine' % n)
    for line in bad:
        print('DISAGREES:', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
    return not bad


if __name__ == '__main__':
    sys.exit(0 if run('--verbose' in sys.argv) else 1)
