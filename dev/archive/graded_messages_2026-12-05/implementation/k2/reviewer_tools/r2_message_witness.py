#!/usr/bin/env python3
"""K2, second reviewer: the move of the rule core changes no message. Runs reviewer 10's cases (r10_rule_table.cases,
y and the full weight; probe at (), (2,), (1,); apply at (2,), (1, 1); entries; C () and (2,)) plus form rows that reach
the core's container branches (a mode-leading probe array of the right and the wrong length, a tuple apply y, a list of
d - 1 modes) through the callers of the old core: jets.check_data, the batch's check, and the oracle's sums
(`y_block_sumsq`) on a ragged and a uniform frame; records `type: message` per case.

    PYTHONPATH=<tree> python -B r2_message_witness.py OUT.json
    python3 r2_message_witness.py --diff BASE.json TREE.json      # exit 1 on any difference

Written independently of the builder's witness; the engine (which K2 leaves alone) is recorded too, as a control.
"""
import json
import os
import sys

if sys.argv[1] == '--diff':
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    diff = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    for k in diff:
        print('DIFF', k, '\n   base:', a.get(k), '\n   tree:', b.get(k))
    print('%d keys, %d differ' % (len(set(a) | set(b)), len(diff)))
    print('RESULT:', 'PASS' if not diff else 'FAIL')
    sys.exit(1 if diff else 0)

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))
import r10_rule_table as r10                       # noqa: E402

import t3toolbox.backend.fitting as bfit            # noqa: E402
import t3toolbox.backend.jets as jets               # noqa: E402
import t3toolbox.backend.sampling_variables as sv   # noqa: E402
import t3toolbox.manifold as t3m                    # noqa: E402
import t3toolbox.uniform_frame_variations_format as ubv   # noqa: E402


def outcome(fn):
    try:
        fn()
        return 'ACCEPT'
    except Exception as e:                          # noqa: BLE001
        return '%s: %s' % (type(e).__name__, e)


record = {}
for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                    ('entries', ())):
    for C in ((), (2,)):
        rng, x, sample = r10._setup(kind, order, C)
        z = r10._z_shapes(kind, order, C)
        y_good = r10._object(rng, kind, z, lambda i, s: s)
        frames = {'ragged': t3m.MANIFOLD.frame(x).data,
                  'uniform': ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x)).data}
        rows = [(label, which, r10._object(rng, kind, z, change))
                for label, which, change, _ in r10.cases(kind, order, C) if which != 'block']
        if kind == 'probe':
            stacked = np.stack([np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 8 - a.shape[-1])]) for a in y_good])
            rows += [('form: mode-leading array, d modes', 'y', stacked),
                     ('form: mode-leading array, d - 1 modes', 'y', stacked[:2]),
                     ('form: a 0-d array', 'y', np.zeros(())),
                     ('form: d - 1 modes as a list', 'y', list(y_good[:2]))]
        else:
            rows += [('form: a tuple', 'y', tuple(y_good for _ in range(3))),
                     ('form: a list', 'y', [y_good])]
        for label, which, obj in rows:
            y, full = (obj, None) if which == 'y' else (y_good, obj)
            key = '%s%s C=%s %s: %s' % (kind, order, C, which, label)
            places = {'batch.check': lambda: bfit.LeastSquaresBatch(kind, order, sample, y, full_weight=full).check(
                r10.SHAPE, stack_shape=C)}
            if which == 'y':
                places['check_data'] = lambda: jets.check_data(kind, order, sample, y, stack_shape=C)
            for fname, frame in frames.items():
                places['oracle/' + fname] = lambda fr=frame: bfit.LeastSquaresOracle().query(
                    fr, bfit.LeastSquaresBatch(kind, order, sample, y, full_weight=full), ('y_block_sumsq',))
                places['engine/' + fname + ' (control)'] = lambda fr=frame: sv.sampling_variables(
                    kind, fr, sample, ('f',), order=order, y=y, full_weight=full)
            for p, fn in places.items():
                record[key + ' @ ' + p] = outcome(fn)
json.dump(record, open(sys.argv[1], 'w'), indent=0, sort_keys=True)
n_acc = sum(v == 'ACCEPT' for v in record.values())
print('%d outcomes recorded (%d ACCEPT, %d raised) in %s' % (len(record), n_acc, len(record) - n_acc, sys.argv[1]))
