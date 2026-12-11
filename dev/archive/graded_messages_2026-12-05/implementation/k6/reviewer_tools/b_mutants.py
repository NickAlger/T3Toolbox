"""K6, build reviewer (Claude), 2026-12-04: my mutants of part A's new functions and refusals, written before the
build (against the design's code, k6/prose_edits.md section 2 / k6/proto/), each with the test files that must kill it.

    python3 b_mutants.py list
    python3 b_mutants.py run TREE OUTDIR [ID ...]       # TREE: a frozen copy of the part's tree (never the repo)

For each mutant: a fresh copy of TREE's t3toolbox/ and tests/ (and pyproject.toml) in OUTDIR/<id>, the replacement
applied (it must occur exactly once: else NOT-APPLICABLE, to be rewritten against the build's text), then
`python -B -m pytest <targets> -q -rf -p no:cacheprovider` there. KILLED lists the failing nodes (the killers);
SURVIVED is a finding unless the mutant is marked as a question (Q). A baseline run of every target on the unmutated
copy comes first and must be green. Serial, one pytest at a time (the machine's rule).
"""
import os
import re
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
J, P, FT = 't3toolbox/backend/jets.py', 't3toolbox/backend/data_preparation.py', 't3toolbox/fitting.py'
TJ, TP = 'tests/test_jets.py', 'tests/test_data_preparation.py'
TD = 'tests/test_dispatch.py -k "jets or preparation or rescale or derivatives or taylor or block_norms"'

# (id, file, old, new, targets, what)
MUTANTS = [
    ('B01', J, 'return tuple(_factorial_scaled(jet_FX, order, True, xnp) for jet_FX in jets)',
     'return tuple(_factorial_scaled(jet_FX, order, False, xnp) for jet_FX in jets)', TJ,
     'probe_derivatives_to_taylor multiplies by k!'),
    ('B02', J, 'return _factorial_scaled(jets, order, True, xnp)', 'return _factorial_scaled(jets, order, False, xnp)',
     TJ, 'apply_derivatives_to_taylor multiplies by k!'),
    ('B03', J, 'return tuple(_factorial_scaled(jet_FX, order, False, xnp) for jet_FX in jets)',
     'return tuple(_factorial_scaled(jet_FX, order, True, xnp) for jet_FX in jets)', TJ,
     'probe_taylor_to_derivatives divides by k!'),
    ('B04', J, 'return _factorial_scaled(jets, order, False, xnp)', 'return _factorial_scaled(jets, order, True, xnp)',
     TJ, 'apply_taylor_to_derivatives divides by k!'),
    ('B05', J, 'factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, jet_FX))\n'
               '        factors_F = factors_F.reshape(factors_F.shape + (1,) * (jet_FX.ndim - len(order)))\n'
               '        jet_FX = xnp.asarray(jet_FX / factors_F if divide else jet_FX * factors_F)\n    return jet_FX',
     'factors_F = xnp.asarray(_factorials(order))\n'
     '        factors_F = factors_F.reshape(factors_F.shape + (1,) * (jet_FX.ndim - len(order)))\n'
     '        jet_FX = xnp.asarray(jet_FX / factors_F if divide else jet_FX * factors_F)\n    return jet_FX',
     TJ, 'the converters promote float32 to float64 (the factors in float64)'),
    ('B06', J, "    if len(value) == 0:\n        raise ValueError('%s: %s has no mode",
     "    if False:\n        raise ValueError('%s: %s has no mode", '%s %s' % (TJ, TP), 'J2: an empty probe object passes'),
    ('B07', J, "\n        _read_jet_axes(value_X, F, 0, 1, name,", "\n        _read_jet_axes(value_X, F, 0, 0, name,", '%s %s' % (TJ, TP),
     'J3: a probe array with no mode axis after F passes'),
    ('B08', J, 'if isinstance(value, (tuple, list)) or _is_packed_vectors(value):',
     'if isinstance(value, tuple) or _is_packed_vectors(value):', '%s %s' % (TJ, TP),
     'J4: a list given to an apply face passes (asarray: read as one array)'),
    ('B09', J, "name.replace(kind, 'probe', 1)", 'name', '%s %s' % (TJ, TP), "J4's words name the face, not its twin"),
    ('B10', J, '        if len(value) != n:\n', '        if len(value) > n:\n', TP,
     'S2: a SHORT per-mode argument passes the count check'),
    ('B11', J, '% (name, what, len(value), first, n))', '% (name, first, n, what, len(value)))', TP,
     "S2's words: the two arguments swapped"),
    ('B12', J, "    _read_jet_axes(jets, tuple(n + 1 for n in order), 0, 0, 'apply_derivatives_to_taylor', 'jets')\n", '',
     TJ, 'J5: apply_derivatives_to_taylor does not read the data against F (a size-1 jet axis broadcasts)'),
    ('B13', J, "'probe_derivatives_to_taylor', 'jets')\n    xnp, _, _ = get_backend(False, tree_contains_jax(jets))",
     "'probe_derivatives_to_taylor', 'jets')\n    xnp, _, _ = get_backend(False, False)", '%s %s' % (TJ, TD),
     'dispatch: probe_derivatives_to_taylor always numpy (jax in: numpy out; under jit: raises)'),
    ('B14', P, 'return xnp.stack([_block_norms_F(y_FXo, len(order), xnp) for y_FXo in y])',
     'return xnp.stack([_block_norms_F(y_FXo, max(len(order) - 1, 0), xnp) for y_FXo in y])', TP,
     'probe_data_block_norms reduces the last jet axis too'),
    ('B15', P, '    return _block_norms_F(y, len(order), xnp)\n\n\ndef entries_data_block_norms(',
     '    return _block_norms_F(y, 0, xnp)\n\n\ndef entries_data_block_norms(', TP,
     'apply_data_block_norms reduces everything (shape ())'),
    ('B16', P, '    return _block_norms_F(y, 0, xnp)\n', '    return _block_norms_F(y, 0, xnp) ** 2\n', TP,
     'entries_data_block_norms returns the squared norm (equal to the norm on data of norm 1)'),
    ('B17', P, 'return [length[j] for j in range(m)]', 'return [length[m - 1 - j] for j in range(m)]', TP,
     '_read_lengths reverses the lengths per variable'),
    ('B18', P, '    if len(order) == 0:\n        raise ValueError(\'%s needs a jet shape',
     '    if False:\n        raise ValueError(\'%s needs a jet shape', TP, 'J8: the direction rescalings accept no jets'),
    ('B19', P, '            tuple(_scale_jet(y_FXo, lengths, xnp) for y_FXo in y))', '            tuple(y))', TP,
     'probe_rescale_direction leaves y unscaled'),
    ('B20', P, 'return tuple(_scale_jet(w_PWo, lengths, xnp) for w_PWo in sample), _scale_jet(y, lengths, xnp)',
     'return tuple(sample), _scale_jet(y, lengths, xnp)', TP, 'apply_rescale_direction leaves the sample unscaled'),
    ('B21', P, 'tuple(_scaled(y_FXo, s_o, xnp, divide=True) for y_FXo, s_o in zip(y, scales)))',
     'tuple(_scaled(y_FXo, s_o, xnp, divide=False) for y_FXo, s_o in zip(y, scales)))', TP,
     'probe_rescale_coordinates multiplies y by the scales'),
    ('B22', P, 'for w_PWo, s_o in zip(sample, scales)), y\n', 'for w_PWo, s_o in zip(sample, scales)), y * 1\n', TP,
     'apply_rescale_coordinates returns a copy of y (equal values; not y itself)'),
    ('B23', P, "    _require_same_count(name, (('sample', sample), ('scales', scales)))", '    pass', TP,
     'S2: apply_rescale_coordinates without its count check (a short scales drops modes)'),
    ('B24', P, "(('sample', sample), ('y', y), ('scales', scales))", "(('sample', sample), ('y', y))", TP,
     'S2: probe_rescale_coordinates does not count scales'),
    ('B25', P, "    _require_ragged(scales, name, 'scales')\n    _require_same_count(name, (('sample', sample), "
               "('scales', scales)))", "    _require_same_count(name, (('sample', sample), ('scales', scales)))", TP,
     'J10: apply_rescale_coordinates takes a packed scales array'),
    ('B26', FT, '        if tuple(np.shape(y_FXo)[-1:]) != (N,):', '        if False:', TP,
     "F2: the frontend's probe face does not read y's widths"),
    ('B27', FT, '    backend_preparation.check_coordinate_scales(scales, widths)\n', '', '%s %s' % (TJ, TP),
     "F1: the frontend's probe face does not check the scales"),
    ('B28', FT, '    return backend_preparation.probe_rescale_coordinates(order, sample, y, scales)',
     '    return backend_preparation.apply_rescale_coordinates(order, sample, y, scales)', '%s %s' % (TJ, TP),
     "the frontend's probe face calls the backend's apply face"),
    ('B29', FT, "    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths "
                "are read off it\n    backend_preparation.check_coordinate_scales(scales, tuple(",
     "    backend_preparation.check_coordinate_scales(scales, tuple(", TP,
     "F1: the frontend's apply face reads the widths before the sample's form (a PackedVectors sample)"),
]


def run_pytest(cwd, targets):
    cmd = '%s -B -m pytest %s -q -rf -p no:cacheprovider' % (PY, targets)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=cwd))
    failed = sorted(set(re.findall(r'^(?:SUB)?FAILED(?:\(.*\))? (\S+::\S+)', r.stdout, flags=re.M)))   # subtests too
    tail = r.stdout.strip().split('\n')[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
    return r.returncode, failed, tail


def copy(tree, dest):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    for sub in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(tree, sub), os.path.join(dest, sub),
                        ignore=shutil.ignore_patterns('__pycache__'))
    if os.path.exists(os.path.join(tree, 'pyproject.toml')):
        shutil.copy(os.path.join(tree, 'pyproject.toml'), dest)


def main():
    if os.environ.get('B6M_TARGETS'):                  # override every mutant's targets (a kill-set comparison)
        MUTANTS[:] = [m[:4] + (os.environ['B6M_TARGETS'],) + m[5:] for m in MUTANTS]
    if sys.argv[1] == 'list':
        for m in MUTANTS:
            print('%s  %-55s  %s' % (m[0], m[5], m[4]))
        return
    tree, out = sys.argv[2], sys.argv[3]
    ids = set(sys.argv[4:])
    chosen = [m for m in MUTANTS if not ids or m[0] in ids]
    base = os.path.join(out, 'baseline')
    copy(tree, base)
    targets = sorted({m[4] for m in chosen})
    base_failed = set()
    for t in targets:
        code, failed, tail = run_pytest(base, t)
        base_failed |= set(failed)
        print('BASELINE %s: %s%s' % (t, tail, '' if not failed else ' FAILED %s' % failed), flush=True)
    shutil.rmtree(base)
    for mid, path, old, new, targets_m, what in chosen:
        dest = os.path.join(out, mid)
        copy(tree, dest)
        full = os.path.join(dest, path)
        text = open(full).read()
        n = text.count(old)
        if n != 1:
            print('%s NOT-APPLICABLE (%d occurrences)  %s' % (mid, n, what), flush=True)
            shutil.rmtree(dest)
            continue
        open(full, 'w').write(text.replace(old, new))
        code, failed, tail = run_pytest(dest, targets_m)
        failed = [f for f in failed if f not in base_failed]      # a node red on the baseline kills nothing
        verdict = 'KILLED' if failed else ('ERROR' if code not in (0, 1, 5) else 'SURVIVED')
        print('%s %s  %s\n     %s\n     killers: %s' % (mid, verdict, what, tail, failed), flush=True)
        shutil.rmtree(dest)


if __name__ == '__main__':
    main()
