#!/usr/bin/env python3
"""K2, the builder's message witness: what "verbatim" means for the move of the rule core, in words.

    PYTHONPATH=<tree> python -B message_witness.py record OUT.json
    python3 message_witness.py compare OLD.json NEW.json

`record` runs every case of reviewer 10's rule table (k1/reviewer_tools/r10_rule_table.py: its `cases`, `_setup`,
`_object`, `_z_shapes`; kinds x jet shapes x C) through the three places that reach the moved core
`_check_against_z` (`jets._check_against_z` before K2, `packing._check_against_z` after): `jets.check_data` on `y`,
the batch's `check` (`y`, the full weight, the block weight: each alone beside a good `y`), and the oracle's
sums-only path (`LeastSquaresOracle().query(frame, batch, ('y_block_sumsq',))`, which never reaches the engine) on a
ragged and on a uniform manifold frame. Each call is recorded as `ACCEPT` or `<exception type>: <message>`, keyed by
the case. `compare` prints every key whose record differs (expected: none) and the counts. Written without reading the
second reviewer's `r2_message_witness.py`, so that the two are independent.
"""
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def _r10():
    spec = importlib.util.spec_from_file_location('r10', HERE.parent / 'k1/reviewer_tools/r10_rule_table.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _said(function):
    try:
        function()
        return 'ACCEPT'
    except Exception as error:                              # every exception, its type and its words
        return '%s: %s' % (type(error).__name__, error)


def record(out):
    import numpy as np
    import t3toolbox.backend.jets as jets
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_manifold as um
    import t3toolbox.uniform_tucker_tensor_train as ut3
    from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle
    r10 = _r10()
    said = {}
    for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                        ('entries', ())):
        for C in ((), (2,)):
            rng, x, sample = r10._setup(kind, order, C)
            frames = {'ragged': t3m.MANIFOLD.frame(x).data,
                      'uniform': um.UNIFORM_MANIFOLD.frame(ut3.UniformTuckerTensorTrain.from_t3(x)).data}
            z = r10._z_shapes(kind, order, C)
            y_good = r10._object(rng, kind, z, lambda i, s: s)
            for label, which, change, expected in r10.cases(kind, order, C):
                key = '%s %s C=%s %s: %s' % (kind, order, C, which, label)
                if which == 'block':
                    shape = change[1] if isinstance(change, tuple) and change and change[0] == 'tuple' else change
                    block = rng.random(shape) + 0.5
                    if isinstance(change, tuple) and change and change[0] == 'tuple':
                        block = tuple(block) if np.ndim(block) else (block,)
                    y, full = y_good, None
                else:
                    obj = r10._object(rng, kind, z, change)
                    block = None
                    y, full = (obj, None) if which == 'y' else (y_good, obj)
                batch = LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=full)
                if which == 'y':
                    said[key + ' | jets.check_data'] = _said(lambda: jets.check_data(kind, order, sample, y, C))
                said[key + ' | batch.check'] = _said(lambda: batch.check(r10.SHAPE, C))
                for layout, frame in frames.items():
                    said[key + ' | oracle sums, ' + layout] = _said(
                        lambda: LeastSquaresOracle().query(frame, batch, ('y_block_sumsq',)))
    pathlib.Path(out).write_text(json.dumps(said, indent=0, sort_keys=True))
    print('%d records written to %s' % (len(said), out))


def compare(old, new):
    a, b = json.loads(pathlib.Path(old).read_text()), json.loads(pathlib.Path(new).read_text())
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    for key in differ:
        print('DIFFERS %s\n  old: %s\n  new: %s' % (key, a.get(key), b.get(key)))
    refusals = sum(v != 'ACCEPT' for v in a.values())
    print('%d records (%d refusals, %d accepted); %d differ' % (len(a), refusals, len(a) - refusals, len(differ)))
    print('RESULT:', 'PASS' if not differ and set(a) == set(b) else 'FAIL')
    return not differ


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2])
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
