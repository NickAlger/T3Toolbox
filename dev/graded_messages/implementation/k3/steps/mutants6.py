"""Mutants of part A's checks, each run against the new test file's class that must kill it (on a copy of the scratch
tree; python -B). Prints KILLED or SURVIVED per mutant.

    python3 mutants6.py TREE COPY [WORD]      (WORD: only the mutants whose label holds it)
"""
import pathlib
import shutil
import subprocess
import sys

TREE, COPY = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
T = 'tests/test_ragged_sequences.py'
MUTANTS = [   # (label, file, old, new, test selector)
    ('the engine accepts one array on a ragged frame (E1 removed)', 't3toolbox/backend/sampling_variables.py',
     "    if packing._form(sample) != 'ragged':\n        if kind == 'entries':",   # in _require_ragged_engine_sample
     "    if packing._form(sample) != 'ragged':\n        if False:", T + '::TestTheRefusals'),
    ('the reader: no dtype check (R1)', 't3toolbox/backend/packing.py',
     "        if not np.issubdtype(dtype, np.integer):\n            raise ValueError('%sindex[%d] must be",
     "        if False:\n            raise ValueError('%sindex[%d] must be", T + '::TestTheRefusals'),
    ('the reader: no shape check (R2)', 't3toolbox/backend/packing.py',
     "        if shape != shapes[0]:", "        if False:", T + '::TestTheRefusals'),
    ('the reader: no guard of its own (R0)', 't3toolbox/backend/packing.py',
     "    if len(index) == 0:\n        raise ValueError('%sthe index has no member",
     "    if False:\n        raise ValueError('%sthe index has no member", T + '::TestTheRefusals'),
    ('a list member read with numpy only (B3)', 't3toolbox/backend/packing.py',
     "    xnp, _, _ = get_backend(False, tree_contains_jax(member))", "    xnp = np",
     T + '::TestEveryIndexPath::test_under_jit_with_traced_members'),
    ('take: a packed index gathered along its modes', 't3toolbox/backend/fitting.py',
     "            sample = _flat_gather(self.sample, 1, n_w, indices)",
     "            sample = _flat_gather(self.sample, 0, n_w, indices)", T + '::TestTheBatchReadsAnIndexInItsForm'),
    ('_W: B0 removed', 't3toolbox/backend/fitting.py', "        if form is None:\n            raise TypeError('LeastSquaresBatch: the sample",
     "        if False:\n            raise TypeError('LeastSquaresBatch: the sample", T + '::TestTheRefusals'),
    ('_uniform_index: no dtype check (R1u)', 't3toolbox/backend/sampling_variables.py',
     "    if not np.issubdtype(dtype, np.integer):                                            # bool is not an np.integer",
     "    if False:", T + '::TestTheUniformLayer'),
    ('a face names the wrong twin', 't3toolbox/backend/entries.py', "'ut3_sampling.ut3_entries')",
     "'ut3_sampling.ut3_entries_corewise_tangent')", T + '::TestRaggedFacesRefuseAUniformObject'),
    ('_check_form: E5 for a bond says one per mode', 't3toolbox/backend/sampling_variables.py',
     "        if per == 'mode':", "        if per in ('mode', 'bond'):", T + '::TestTheRefusals'),
    ('the translation hands the plain entries kind its array', 't3toolbox/optimizers.py',
     '            sample = tuple(sample)  ', '            sample = sample  ', T + '::TestTheReleasedCallForm'),
    ('the translation one-hots the array (entries_derivatives)', 't3toolbox/optimizers.py',
     'jets.index_to_one_hot(tuple(main), shape)', 'jets.index_to_one_hot(main, shape)',
     T + '::TestTheReleasedCallForm'),
    ('_sample_shape returns () for a non-sequence ("0 arrays")', 't3toolbox/tucker_tensor_train.py',
     'isinstance(ww, (tuple, list)) else None', 'isinstance(ww, (tuple, list)) else ()',
     T + '::TestTheRefusals::test_the_ambient_transposes_read_the_form_first'),
    ("the oracle's own sums skip the engine's rule for the sample", 't3toolbox/backend/fitting.py',
     '                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]))\n',
     '                pass\n',
     T + "::TestTheBatchReadsAnIndexInItsForm::test_the_oracle_s_own_sums_read_the_sample_by_the_engine_s_rule"),
]
for label, path, old, new, sel in [m for m in MUTANTS if len(sys.argv) < 4 or sys.argv[3] in m[0]]:
    if COPY.exists():
        shutil.rmtree(COPY)
    shutil.copytree(TREE, COPY, ignore=shutil.ignore_patterns('__pycache__'))
    f = COPY / path
    text = f.read_text()
    n = text.count(old)
    if n < 1:
        print('%-60s NOT APPLIED (%d)' % (label, n))
        continue
    f.write_text(text.replace(old, new))
    r = subprocess.run([PY, '-B', '-m', 'pytest', sel, '-x', '-q', '-p', 'no:cacheprovider', '-W', 'ignore'],
                       cwd=COPY, env={'PYTHONPATH': str(COPY), 'PATH': '/usr/bin:/bin', 'HOME': '/tmp'},
                       capture_output=True, text=True)
    print('%-60s %s (replaced %d)' % (label, 'KILLED' if r.returncode else 'SURVIVED', n), flush=True)
shutil.rmtree(COPY)
