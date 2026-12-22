#!/usr/bin/env python3
"""K1 part 5's mutations (plan §3 item 6, the build notes' §5 ruling 10, the prose review's finding 2), each against one
test file (and, where named, a -k filter).
    python part5_mutations.py REPO SCRATCH [LABEL_PREFIX ...]
Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then the named test file with -x -q -n 2, python -B. CAUGHT if it fails. The copy is deleted after each mutant.
"""
import os, shutil, subprocess, sys
PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
JE = 't3toolbox/backend/jets.py'
FR = 't3toolbox/fitting.py'
DM = 'tests/test_data_metric.py'
TJ = 'tests/test_jets.py'
MUTANTS = [
    ('R1 the metric replaced by r (no weight applied)', JE,
     '    if squared is not None:\n        r_X = squared * r_X', '    if False:\n        r_X = squared * r_X', DM, None),
    ('R2 the block weight\'s square dropped (test_data_metric)', JE,
     'squared = xnp.reshape(block_X * block_X,', 'squared = xnp.reshape(block_X,', DM, None),
    ('R2b the same, against the hand misfit of test_sampling_typed', JE,
     'squared = xnp.reshape(block_X * block_X,', 'squared = xnp.reshape(block_X,', 'tests/test_sampling_typed.py',
     'TestTheHelpers'),
    ('R3 _taylor_block_weight: the factors on the leading axes', JE,
     'return table * factors_F.reshape((1,) * lead + factors_F.shape)',
     'return table * factors_F.reshape(factors_F.shape + (1,) * lead)', TJ, None),
    ('R4 _taylor_block_weight: the factors in float64 whatever the table', JE,
     '    factors_F = xnp.asarray(_factorials(order), dtype=dtype)\n    return table',
     '    factors_F = xnp.asarray(_factorials(order))\n    return table', TJ, None),
    ('R5 the frontend re-exports an old name', FR,
     '    index_to_one_hot,\n)\n', '    index_to_one_hot,\n)\ndata_metric = probe_data_metric\n', TJ,
     'TestFrontendReach'),
    ('R6 t3toolbox.fitting loses a new name from __all__', FR,
     "'probe_data_metric', 'apply_data_metric', 'entries_data_metric',", "'apply_data_metric', 'entries_data_metric',",
     TJ, 'TestFrontendReach'),
    ('R7 _read_full_weight lets r\'s size-1 stack axis broadcast (a weight grows r; the review\'s finding 2)', JE,
     'a != b and (k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)',
     'a != b and (k < exact_lead or (edge and k == len(r_shape) - 1) or (a != 1 and b != 1))', DM, None),
    ('R8 prepare: the data multiplied by the factorials, not divided', JE,
     '    y_taylor = _scale_slots(kind, y, order, True, xnp)\n    if block_weight is None:',
     '    y_taylor = _scale_slots(kind, y, order, False, xnp)\n    if block_weight is None:', TJ,
     'test_no_weight_returns_the_factorials'),
]
repo, scratch, *only = sys.argv[1:]
for label, path, old, new, testfile, k in MUTANTS:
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
    cmd = [PY, '-B', '-m', 'pytest', testfile, '-x', '-q', '-n', '2', '-p', 'no:cacheprovider'] + (['-k', k] if k else [])
    r = subprocess.run(cmd, cwd=m, env=dict(os.environ, PYTHONPATH=m), capture_output=True, text=True)
    print('%-90s %s  (%s%s: %s)' % (label, 'CAUGHT' if r.returncode else 'SURVIVED', testfile,
                                    ' -k ' + k if k else '', (r.stdout.strip().splitlines() or ['?'])[-1]), flush=True)
    shutil.rmtree(m)
