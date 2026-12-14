"""K1 part 5: the re-based tests witnessed against the old one-weight functions, once, before they are deleted.

    PYTHONPATH=$PWD:dev/graded_messages/implementation/k1 WITNESS_OUT=OUT.txt \\
        python -B -m pytest -p part5_witness tests/test_data_metric.py ... -k "not TestFrontendReach" -p no:cacheprovider
    python3 part5_witness.py --placements          # the tests' reshape placements against blocks_to_weight

A pytest plugin (run on the tree after part 5's step 1, while `data_metric`, `blocks_to_weight`,
`derivative_weight_to_taylor_weight` and `prepare_derivative_data` still exist). It wraps the module attributes of
`backend/jets.py` that the re-based tests call (the three metrics, the two `prepare_*`, `derivative_block_weight_to_taylor`;
the tests and the batch call them as attributes), and on every call on numpy arrays also computes the old function on
the same inputs, the block weight placed by `blocks_to_weight` (and multiplied into the full weight where both are
given), and compares. Classes: `bitwise` (values, dtype, shape), `rounding` (both weights: `b^2 f^2` against
`(b f)^2`; relative 1e-6 in float32, 1e-14 in float64), `old refused` (with the message), `differs` (a failure of the
re-base), `dtype` (a documented change of dtype). Calls on jax arrays and tracers, and calls that raise, are not
witnessed. Not a test; `TestFrontendReach` must be deselected (it compares function objects by identity).
"""
import collections
import functools
import inspect
import os
import sys

import numpy as np

_RECORD = collections.defaultdict(collections.Counter)      # node -> Counter((function, class))
_NOTES = collections.defaultdict(set)
_NODE = ['<collection>']


def _is_jax(tree):
    from t3toolbox.backend.common import tree_contains_jax
    return tree_contains_jax(tree)


def _arrays(value):
    return [np.asarray(a) for a in value] if isinstance(value, (tuple, list)) else [np.asarray(value)]


def _compare(new, old, both):
    a, b = _arrays(new), _arrays(old)
    if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b)):
        return 'differs', 'shapes %s %s' % ([x.shape for x in a], [y.shape for y in b])
    if any(x.dtype != y.dtype for x, y in zip(a, b)):
        return 'dtype', 'dtypes %s %s' % ({str(x.dtype) for x in a}, {str(y.dtype) for y in b})
    if all(np.array_equal(x, y) for x, y in zip(a, b)):
        return 'bitwise', ''
    tol = max(1e-6 if x.dtype == np.float32 else 1e-14 for x in a)
    err = max(float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(y))), 1e-300)) for x, y in zip(a, b))
    if both and err <= tol:
        return 'rounding', ''
    return 'differs', 'relative %.3g' % err


def _record(function, verdict, note=''):
    _RECORD[_NODE[0]][(function, verdict)] += 1
    if note:
        _NOTES[(_NODE[0], function, verdict)].add(note[:160])


def _old_weight(jets, kind, order, r, block, full):
    placed = None if block is None else jets.blocks_to_weight(kind, order, np.asarray(block), r)
    if full is None:
        return placed
    if placed is None:
        return full
    if kind == 'probe' and isinstance(r, (tuple, list)):
        return [placed[i] * np.asarray(full[i]) for i in range(len(full))]
    return placed * np.asarray(full)


def _wrap_metric(jets, name, kind):
    original = getattr(jets, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        bound = inspect.signature(original).bind(*args, **kwargs)
        a = bound.arguments
        if _is_jax(tuple(a.values())):
            return out
        order = a.get('order', ())
        try:
            old = jets.data_metric(a['r'], _old_weight(jets, kind, tuple(order), a['r'], a['block_weight'],
                                                       a['full_weight']), a['minibatch_scale'])
        except Exception as error:                                          # noqa: BLE001: recorded, read by hand
            _record(name, 'old refused', '%s: %s' % (type(error).__name__, error))
            return out
        verdict, note = _compare(out, old, a['block_weight'] is not None and a['full_weight'] is not None)
        _record(name, verdict, note)
        return out
    return wrapper


def _wrap_prepare(jets, name, kind):
    original = getattr(jets, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        a = inspect.signature(original).bind(*args, **kwargs)
        a.apply_defaults()
        a = a.arguments
        if _is_jax(tuple(a.values())):
            return out
        order, y, block, validation = tuple(a['order']), a['y'], a['block_weight'], a['validation']
        try:
            placed = None if block is None else jets.blocks_to_weight(kind, order, np.asarray(block), y)
            old = jets.prepare_derivative_data(kind, order, y, placed, validation)
        except Exception as error:                                          # noqa: BLE001
            _record(name, 'old refused', '%s: %s' % (type(error).__name__, error))
            return out
        for part, n, o in (('y', out[0], old[0]), ('validation', out[2], old[2])):
            if n is None or o is None:
                _record(name + ':' + part, 'bitwise' if n is None and o is None else 'differs')
            else:
                _record(name + ':' + part, *_compare(n, o, False))
        new_placed = jets.blocks_to_weight(kind, order, out[1], out[0])
        _record(name + ':block', *_compare(new_placed, old[1], False))
        return out
    return wrapper


def _wrap_derivative_block(jets):
    name = 'derivative_block_weight_to_taylor'
    original = getattr(jets, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        a = inspect.signature(original).bind(*args, **kwargs).arguments
        if _is_jax(tuple(a.values())):
            return out
        order, block = tuple(a['order']), np.asarray(a['block_weight'])
        kind = 'probe' if block.ndim == len(order) + 1 else 'apply'
        try:
            old = jets.derivative_weight_to_taylor_weight(kind, order, block.reshape(block.shape + (1,)))
        except Exception as error:                                          # noqa: BLE001
            _record(name, 'old refused', '%s: %s' % (type(error).__name__, error))
            return out
        _record(name, *_compare(np.asarray(out).reshape(np.shape(out) + (1,)), old, False))
        return out
    return wrapper


def pytest_configure(config):
    import t3toolbox.backend.jets as jets
    for kind in ('probe', 'apply', 'entries'):
        setattr(jets, kind + '_data_metric', _wrap_metric(jets, kind + '_data_metric', kind))
    for kind in ('probe', 'apply'):
        setattr(jets, 'prepare_%s_derivative_data' % kind,
                _wrap_prepare(jets, 'prepare_%s_derivative_data' % kind, kind))
    jets.derivative_block_weight_to_taylor = _wrap_derivative_block(jets)


def pytest_runtest_setup(item):
    _NODE[0] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get('WITNESS_OUT', 'part5_rebase_witness.txt')
    with open(out, 'w') as f:
        totals = collections.Counter()
        for node in sorted(_RECORD):
            f.write('%s\n' % node)
            for (function, verdict), n in sorted(_RECORD[node].items()):
                totals[verdict] += n
                f.write('    %-48s %-12s %d\n' % (function, verdict, n))
                for note in sorted(_NOTES.get((node, function, verdict), ())):
                    f.write('        %s\n' % note)
        f.write('\nTOTALS %s (exit status of the run: %s)\n' % (dict(totals), exitstatus))


def placements():
    '''The tests' reshape placements (test_block_sums.weight_forms, test_jets TestCheckers 'from its blocks') against
    blocks_to_weight: array_equal and dtype, over the three kinds, jet shapes, W and C.'''
    import t3toolbox.backend.jets as jets
    rng, n = np.random.default_rng(0), 0
    for kind in ('probe', 'apply', 'entries'):
        for order in (((),) if kind == 'entries' else ((), (2,), (1, 2))):
            F = tuple(k + 1 for k in order)
            for W in ((3,), (2, 4)):
                for C in ((), (2,)):
                    body = F + W + C
                    y = [np.zeros(body + (N,)) for N in (4, 5, 6)] if kind == 'probe' else np.zeros(
                        body if kind == 'apply' else W + C)
                    blocks = 0.5 + rng.random(((3,) if kind == 'probe' else ()) + F)
                    test = blocks.reshape(blocks.shape + (1,) * (len(W) + len(C) + (kind == 'probe')))
                    library = jets.blocks_to_weight(kind, order, blocks, y)
                    assert test.shape == library.shape and np.array_equal(test, library), (kind, order, W, C)
                    n += 1
    print('placements: %d cases, the reshape equals blocks_to_weight (shape and values)' % n)


if __name__ == '__main__' and '--placements' in sys.argv:
    placements()
