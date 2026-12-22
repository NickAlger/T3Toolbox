#!/usr/bin/env python3
"""K1 part 3's mutations (note §6.4's part-3 rows, the reviewer's M8, and a few more), each against one test file.

    python part3_mutations.py REPO SCRATCH [LABEL_PREFIX ...]

Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then the named test file with -x -q -n 2, python -B. CAUGHT if it fails. The copy is deleted after each mutant.
"""
import os, shutil, subprocess, sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
JE = 't3toolbox/backend/jets.py'
MUTANTS = [
    ('P1 the block weight applied after the flip in probe_jet_to_dual_jet', JE,
     'return tuple(xnp.asarray(_flipped(_metric(jet_X, block_X, full_X, None, xnp), len(order)))',
     'return tuple(xnp.asarray(_metric(_flipped(_metric(jet_X, None, full_X, None, xnp), len(order)), block_X, None, '
     'None, xnp))', 'tests/test_jets.py'),
    ('P2 derivative_block_weight_to_taylor divides', JE,
     'return _taylor_weight(block_weight, order, len(shape) - m, xnp)',
     'return block_weight / _taylor_weight(np.ones(shape), order, len(shape) - m, xnp)', 'tests/test_jets.py'),
    ('P3 probe_data_metric skips the check of r\'s own F', JE,
     "            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))\n",
     '            pass\n', 'tests/test_data_metric.py'),
    ('M8 _metric dtype from r_X alone', JE, 'dtype = _lowest_precision_dtype(xnp, r_X, block_X, full_X)',
     'dtype = _lowest_precision_dtype(xnp, r_X)', 'tests/test_data_metric.py'),
    ('P4 the inverse divides without the block weight', JE,
     'diagonal = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, xnp)',
     'diagonal = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), None, full_X, None, xnp)', 'tests/test_jets.py'),
    ('P5 check_data lets y have a W of 1', JE,
     'loose = range(first, first + len(C)) if exact else',
     'loose = range(first - len(W), first + len(C)) if exact else', 'tests/test_jets.py'),
    ('P6 prepare with no block weight returns ones, not the k! table', JE,
     'table_F = xnp.asarray(_factorials(order), dtype=dtype)',
     'table_F = xnp.ones(tuple(n + 1 for n in order), dtype=dtype)', 'tests/test_jets.py'),
    ('P7 the full weight\'s edge loose in the metrics', JE,
     'a != b and (k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)',
     'a != b and (k < exact_lead or a != 1)', 'tests/test_data_metric.py'),
    ('P8 the packed full weight read against the ragged rule (mode axis loose)', JE,
     "        _read_full_weight(r, full_weight, 1 + m, True, name, '')",
     "        _read_full_weight(r, full_weight, m, True, name, '')", 'tests/test_data_metric.py'),
]

repo, scratch, *only = sys.argv[1:]
for label, path, old, new, testfile in MUTANTS:
    if only and not any(label.startswith(o) for o in only):
        continue
    m = os.path.join(scratch, 'm')
    shutil.rmtree(m, ignore_errors=True)
    os.makedirs(m)
    for d in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(repo, d), os.path.join(m, d), ignore=shutil.ignore_patterns('__pycache__'))
    p = os.path.join(m, path)
    text = open(p).read()
    assert text.count(old) == 1, (label, text.count(old))
    open(p, 'w').write(text.replace(old, new))
    r = subprocess.run([PY, '-B', '-m', 'pytest', testfile, '-x', '-q', '-n', '2', '-p', 'no:cacheprovider'], cwd=m,
                       env=dict(os.environ, PYTHONPATH=m), capture_output=True, text=True)
    print('%-80s %s  (%s: %s)' % (label, 'CAUGHT' if r.returncode else 'SURVIVED', testfile,
                                   (r.stdout.strip().splitlines() or ['?'])[-1]), flush=True)
    shutil.rmtree(m)
