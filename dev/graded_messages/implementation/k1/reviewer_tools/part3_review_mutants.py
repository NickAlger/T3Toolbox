"""Reviewer 7: mutations of K1 part 3's built text, each run against my tools and (optionally) the part's tests.

    python part3_review_mutants.py REPO SCRATCH [--tests tests/test_data_metric.py tests/test_jets.py ...] [--only P1,P3]

Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then part3_pins.py --api new and part3_refusals.py, and the given tests with -x -n 2 -q -p no:cacheprovider, all
with python -B. The driver prints each column; it does not judge (read every column: a tool may catch what the
part's tests miss, and the review asks whether the part's OWN tests catch each).

THE PATTERNS ARE WRITTEN FROM THE BUILT TEXT, at the review (the build did not exist when this file was written):
each entry below has its intent; fill `old` / `new` from `git diff` of jets.py, check that `old` occurs once. Part 2's
M8, M1, M12 (part2_review_mutants.py) are rerun against part 3's metric tests too (`--only M8,M1,M12 --tests
tests/test_data_metric.py tests/test_jets.py`), after checking their texts still occur once in `_metric`.
"""
import argparse
import os
import shutil
import subprocess

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
HERE = os.path.dirname(os.path.abspath(__file__))
JE = 't3toolbox/backend/jets.py'

# name: (path, old, new). None: to be written from the build. The intent is the name.
MUTANTS = {
    'P1 the inverse divides at the flipped slot': (JE,
        'diagonal = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, xnp)',
        'diagonal = _flipped(xnp.broadcast_to(_metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, '
        'xnp), jet_X.shape), m)'),
    'P2 the probe forward converter flips before weighing': (JE,
        'return tuple(xnp.asarray(_flipped(_metric(jet_X, block_X, full_X, None, xnp), len(order)))',
        'return tuple(xnp.asarray(_metric(_flipped(jet_X, len(order)), block_X, full_X, None, xnp))'),
    'P3 the probe forward converter accepts a packed jet': (JE,
        "_probe_pairs(order, jet, block_weight, full_weight, 'probe_jet_to_dual_jet', True, 'the jet')",
        "_probe_pairs(order, jet, block_weight, full_weight, 'probe_jet_to_dual_jet', False, 'the jet')"),
    'P4 a packed full weight: the mode axis unchecked (mode 0 only)': (JE,
        "_read_full_weight(r, full_weight, 1 + m, True, name, '')",
        "_read_full_weight(r[0], full_weight[0], m, True, name, '')"),
    'P5 prepare returns broadcast_to (read-only)': (JE,
        "block_taylor = table_F * xnp.ones(d + (1,) * m, dtype=dtype) if kind == 'probe' else table_F",
        "block_taylor = xnp.broadcast_to(table_F, d + F) if kind == 'probe' else table_F"),
    'P6 prepare reads mode 0 dtype only': (JE,
        'dtype = _lowest_precision_dtype(xnp, *_arrays(kind, y_taylor))',
        'dtype = _lowest_precision_dtype(xnp, _arrays(kind, y_taylor)[0])'),
    'P7a probe_data_metric dispatch reads only r': (JE,
        'get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))\n    out = [',
        'get_backend(False, tree_contains_jax((r,)))\n    out = ['),
    'P7b prepare dispatch reads only y': (JE,
        'tree_contains_jax((y, block_weight, validation))', 'tree_contains_jax((y,))'),
    'P8 probe: r\'s own F unchecked (ragged)': (JE,
        "            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))", '            pass'),
    'P9 the k! divides': (JE,
        'return weight_X * factors_F.reshape((1,) * lead', 'return weight_X / factors_F.reshape((1,) * lead'),
    'P10 the k! on the leading axes': (JE,
        'factors_F.reshape((1,) * lead + factors_F.shape + (1,) * (weight_X.ndim - lead - m))',
        'factors_F.reshape(factors_F.shape + (1,) * (weight_X.ndim - m))'),
    'P11 the inverse does not cast the dual jet first': (JE,
        'jet_X = _flipped(xnp.asarray(dual_X, dtype=dtype), m)', 'jet_X = _flipped(xnp.asarray(dual_X), m)'),
    'P12 the inverse without np.errstate': (JE,
        "    with np.errstate(divide='ignore', invalid='ignore'):", '    if True:'),
    'P13 a tuple block weight accepted': (JE,
        "    if isinstance(block_weight, (tuple, list)):\n        raise TypeError('%s: the block weight is one array",
        "    if False:\n        raise TypeError('%s: the block weight is one array"),
    'P14 a ragged r with a packed full weight: no TypeError': (JE,
        "            if not isinstance(full_weight, (tuple, list)):\n                raise TypeError(",
        "            if False:\n                raise TypeError("),
    'P15 check_data: y allowed a size-1 W': (JE,
        'loose = range(first, first + len(C)) if exact else', 'loose = range(first - len(W), first + len(C)) if exact else'),
    'P16 check_data: the modes\' C pattern not compared': (JE,
        "            if pattern != patterns[0]:\n                raise ValueError('%s of the probe kind: the d",
        "            if False:\n                raise ValueError('%s of the probe kind: the d"),
    'P18 prepare: the k! applied twice to a given block weight': (JE,
        'block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)',      # refit after round 1's fix
        'block_taylor = _taylor_weight(_taylor_block_weight(block_weight, order, len(d), xnp), order, len(d), xnp)'),
    'P19 the full weight\'s edge loose': (JE,
        '(k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)', '(k < exact_lead or a != 1)'),
    'P20 the full weight\'s jet axes loose': (JE,
        '(k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)',
        '((edge and k == len(r_shape) - 1) or a != 1)'),
    'P21 the full weight\'s rank unchecked': (JE,
        '    if len(full_shape) != len(r_shape) or any(', '    if any('),
    'P22 apply: r\'s own F unchecked': (JE, '    _read_jet_axes(r, F, 0, 0, name, what)\n    _read_block_weight(block_weight, F,',
        '    _read_block_weight(block_weight, F,'),
    'P23 prepare probe: validation count unchecked': (JE,
        "if kind == 'probe' and validation is not None and len(validation) != len(y):", 'if False:'),
    'P24 derivative_block_weight_to_taylor: rank m + 2 accepted': (JE,
        'if len(shape) not in (m, m + 1) or shape[len(shape) - m:] != F:', 'if shape[len(shape) - m:] != F:'),
    'P25 the scale not checked': (JE, 'if minibatch_scale is not None and np.ndim(minibatch_scale) != 0:\n        raise '
                                  "ValueError('%s: the minibatch", "if False:\n        raise ValueError('%s: the minibatch"),
    'P26 the probe converters\' block weight unchecked (shape)': (JE,
        "        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)\n        if full_weight",
        '        if full_weight'),
    # added by reviewer 8 (2026-12-01)
    'P27 derivative_block_weight_to_taylor accepts None': (JE,
        '    if block_weight is None or isinstance(block_weight, (tuple, list)):\n        raise TypeError(\'derivative_block',
        '    if isinstance(block_weight, (tuple, list)):\n        raise TypeError(\'derivative_block'),
    'P28 the probe pairs give every mode block row 0': (JE,
        'return order, [(r[i], None if block_weight is None else block_weight[i],',
        'return order, [(r[i], None if block_weight is None else block_weight[0],'),
    'P29 prepare: validation not converted': (JE,
        'validation_taylor = None if validation is None else _scale_slots(kind, validation, order, True, xnp)\n'
        '    return y_taylor, block_taylor, validation_taylor\n\n\n######',
        'validation_taylor = validation\n    return y_taylor, block_taylor, validation_taylor\n\n\n######'),
    'P30 the inverse keeps an integer dual jet (ruling 53 undone)': (JE,
        '    if dtype is None:\n        dtype = np.dtype(xnp.result_type(float))\n    jet_X = _flipped(',
        '    jet_X = _flipped('),
    'P31 the inverse with only a full weight: no division': (JE,
        '    if block_X is None and full_X is None:\n        return xnp.asarray(jet_X)',
        '    if block_X is None:\n        return xnp.asarray(jet_X)'),
    # aimed at round 1's fix of finding 1 (reviewer 8)
    'P32 _taylor_block_weight: no copy (asarray)': (JE,
        'table = xnp.array(block_weight, dtype=dtype)', 'table = xnp.asarray(block_weight, dtype=dtype)'),
    'P33 _taylor_block_weight: no cast of an integer table': (JE,
        '    if dtype is None:\n        dtype = np.dtype(xnp.result_type(float))\n    table = xnp.array(',
        '    table = xnp.array('),
    'P34 prepare: the block weight back through _taylor_weight': (JE,
        'block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)',
        'block_taylor = _taylor_weight(block_weight, order, len(d), xnp)'),
    'P35 derivative_block_weight_to_taylor back through _taylor_weight': (JE,
        'return _taylor_block_weight(block_weight, order, len(shape) - m, xnp)',
        'return _taylor_weight(block_weight, order, len(shape) - m, xnp)'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo')
    ap.add_argument('scratch')
    ap.add_argument('--tests', nargs='*', default=[])
    ap.add_argument('--only')
    a = ap.parse_args()
    for name, (path, old, new) in MUTANTS.items():
        if a.only and name.split()[0] not in a.only.split(','):
            continue
        if old is None:
            print('%-60s NOT WRITTEN (fill from the built text)' % name[:60])
            continue
        m = os.path.join(a.scratch, 'm')
        shutil.rmtree(m, ignore_errors=True)
        for d in ('t3toolbox', 'tests'):
            shutil.copytree(os.path.join(a.repo, d), os.path.join(m, d))
        p = os.path.join(m, path)
        s = open(p).read()
        assert s.count(old) == 1, (name, s.count(old))
        open(p, 'w').write(s.replace(old, new))
        env = dict(os.environ, PYTHONPATH=m + os.pathsep + HERE)
        results = []
        for tool, extra in (('part3_pins.py', ['--api', 'new']), ('part3_refusals.py', [])):
            r = subprocess.run([PY, '-B', os.path.join(HERE, tool)] + extra, env=env, cwd=a.scratch,
                               capture_output=True, text=True, timeout=1800)
            last = (r.stdout.strip().splitlines() or ['?'])[-1]
            results.append('%s: %s' % (tool.split('.')[0], last if 'checks' in last else 'ERROR ' + r.stderr[-200:]))
        if a.tests:
            r = subprocess.run([PY, '-B', '-m', 'pytest', '-x', '-n', '2', '-q', '-p', 'no:cacheprovider'] + a.tests,
                               env=env, cwd=m, capture_output=True, text=True, timeout=3600)
            last = (r.stdout.strip().splitlines() or ['?'])[-1]
            results.append('tests: %s' % last)
        print('%s\n    %s' % (name, '\n    '.join(results)))
    shutil.rmtree(os.path.join(a.scratch, 'm'), ignore_errors=True)


if __name__ == '__main__':
    main()
