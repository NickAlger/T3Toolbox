#!/usr/bin/env python3
"""K1 part 4's mutations (note §6.4's part-4 rows, prose §8.11 (c), build plan §5), each against one test file (and,
where named, a -k filter).
    python part4_mutations.py REPO SCRATCH [LABEL_PREFIX ...]
Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then the named test file with -x -q -n 2, python -B. CAUGHT if it fails. The copy is deleted after each mutant.
"""
import os, shutil, subprocess, sys
PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
FI = 't3toolbox/backend/fitting.py'
UF = 't3toolbox/backend/uniform_fitting.py'
ODS = 'tests/test_oracle_data_space.py'
MUTANTS = [
    ('Q1 the oracle\'s sums without the broadcast to z\'s shape (ragged)', FI,
     '            y_z = xnp.broadcast_to(xnp.asarray(y[i]), per_mode[i])', '            y_z = xnp.asarray(y[i])',
     'tests/test_block_sums.py', None),
    ('Q2 take gathers nothing for the full weight', FI,
     "        full = _take_data_space(self.kind, m, W, self.full_weight, indices, 'the full weight')",
     '        full = self.full_weight', ODS, None),
    ('Q3 the selection of y removed from the oracle\'s sums (the product kept)', FI,
     '    y = _selected(ut3_operations.pack_if_ragged(y, N), mode_sizes, xnp)',
     '    y = xnp.asarray(ut3_operations.pack_if_ragged(y, N))', ODS, None),
    ('Q4 the full weight not masked in the oracle\'s sums', FI,
     '    full = None if full is None else _selected(ut3_operations.pack_if_ragged(full, N), mode_sizes, xnp)',
     '    full = None if full is None else xnp.asarray(ut3_operations.pack_if_ragged(full, N))', ODS, None),
    ('Q5 pack_batch does not compare the mode sizes', UF, '                if a != b:\n', '                if False:\n',
     ODS, None),
    ('Q6 pack_batch does not check the modes\' size-1 pattern (left to pack_vectors)', UF,
     '                if head != heads[0]:\n', '                if False:\n', ODS, None),
    ('Q7 the oracle\'s sums without their check of y', FI,
     '    if value is None:\n        return\n    start = first',
     "    if value is None or what == 'the data y':\n        return\n    start = first", ODS, None),
    ('Q8 the oracle\'s sums without their check of the full weight', FI,
     '    if value is None:\n        return\n    start = first',
     "    if value is None or what == 'the full weight':\n        return\n    start = first", ODS, None),
    ('Q9 the oracle\'s sums without their check of the block weight', FI,
     "    jets._read_block_weight(block, ((d,) if kind == 'probe' else ()) + (F if kind != 'entries' else ()), kind,",
     "    (lambda *a: None)(block, ((d,) if kind == 'probe' else ()) + (F if kind != 'entries' else ()), kind,",
     ODS, None),
    ('Q9b the same, against the display test', FI,
     "    jets._read_block_weight(block, ((d,) if kind == 'probe' else ()) + (F if kind != 'entries' else ()), kind,",
     "    (lambda *a: None)(block, ((d,) if kind == 'probe' else ()) + (F if kind != 'entries' else ()), kind,",
     'tests/backend/test_optimizer_display.py', 'validation_block'),
    ('Q10 the oracle\'s sums pack a ragged y before checking it (the order check-pack-mask)', FI,
     '        ragged = isinstance(value, (tuple, list))           # check, then pack',
     '        value = None if value is None else ut3_operations.pack_if_ragged(value, N); ragged = False  # check, then pack',
     ODS, None),
    ('Q11 the block weight dropped from the oracle\'s call of the engine', FI,
     'args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=batch.full_weight,',
     'args = dict(order=batch.order, y=batch.y, block_weight=None, full_weight=batch.full_weight,',
     'tests/test_least_squares_oracle.py', None),
    ('Q12 take gathers the block weight', FI,
     'block_weight=self.block_weight, full_weight=full,',
     "block_weight=_take_data_space(self.kind, m, W, self.block_weight, indices, 'the block weight'), "
     'full_weight=full,', ODS, None),
    ('Q13 shared_over gives the block weight C axes (the harness)', 'tests/_fits.py',
     '        return placed(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),\n',
     '        return placed(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y), '
     'block_weight=each(fit.batch.block_weight),\n', 'tests/backend/test_curvature.py', 'stacked_equals_per_element'),
    ('Q14 the translation passes the old probe weight as a full weight', 't3toolbox/optimizers.py',
     'LeastSquaresBatch(kind, (), sample, data, block_weight=block)',
     'LeastSquaresBatch(kind, (), sample, data, full_weight=block)', 'tests/test_optimizers_frontend.py',
     'TestTheTranslation or TestReview4aChecks'),
    ('Q15 the translation passes the derivative block weight as a full weight', 't3toolbox/optimizers.py',
     'jets.affine_jet(main, pp), y, block_weight=block)', 'jets.affine_jet(main, pp), y, full_weight=block)',
     'tests/test_optimizers_frontend.py', 'TestTheTranslation'),
    # review r1 (findings 2 and 3)
    ('Q18 the translation gives a derivative kind with no weight no block weight (not the k! table)',
     't3toolbox/optimizers.py', 'jets.affine_jet(main, pp), y, block_weight=block)',
     'jets.affine_jet(main, pp), y, block_weight=None if w is None else block)', 'tests/test_optimizers_frontend.py',
     None),
    ('Q19 shared_over leaves the full weight without its C axes (the harness)', 'tests/_fits.py',
     '        return placed(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),\n'
     '                                                  full_weight=each(fit.batch.full_weight)))',
     '        return placed(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),\n'
     '                                                  full_weight=fit.batch.full_weight))',
     'tests/backend/test_curvature.py', 'stacked_with_a_full_weight'),
    ('Q20 at_element leaves the full weight with its C axes (the harness)', 'tests/_fits.py',
     '        return picked(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),\n'
     '                                                  full_weight=each(fit.batch.full_weight)))',
     '        return picked(value)\n    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),\n'
     '                                                  full_weight=fit.batch.full_weight))',
     'tests/backend/test_curvature.py', 'stacked_with_a_full_weight'),
    ('Q16 the batch\'s check skips the full weight', FI,
     '        if self.full_weight is not None:\n            jets._check_of_type_of_z(',
     '        if False:\n            jets._check_of_type_of_z(', 'tests/test_jets.py', None),
    ('Q17 the batch\'s check skips the block weight', FI,
     "        jets._read_block_weight(self.block_weight, block_shape, self.kind, self.order, 'LeastSquaresBatch.check')",
     '        pass', ODS, None),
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
