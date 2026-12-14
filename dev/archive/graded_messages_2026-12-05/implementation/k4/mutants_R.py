#!/usr/bin/env python3
"""K4 part R's mutants (note §5.3, part R's rows, and part R's own branches): each one substitution in a scratch copy of
a tree built through part R, then the named tests run there; a kill is any FAILED or SUBFAILED line.

    python3 mutants_R.py ROOT SCRATCH PYTHON
"""
import os
import shutil
import subprocess
import sys

ROOT, SCRATCH, PY = sys.argv[1:4]
U, M, P, O = ('t3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py', 't3toolbox/fitting.py',
              't3toolbox/optimizers.py')
T = 'tests/test_packed_frontend.py::'
MUTANTS = [
    ('E1 passes a backend batch', P, '    if isinstance(batch, fb.LeastSquaresBatch):                                                 # E1',
     '    if False:', T + 'TestWhereABatchEnters'),
    ('E2 passes a ragged batch on a uniform point', P, "    if form == 'ragged' and uniform:", '    if False:',
     T + 'TestWhereABatchEnters'),
    ('the residual not wrapped', P, '        return self._per_mode(self.backend.residual)',
     '        return self.backend.residual', T + 'TestTheLocalModel'),
    ("the translation packs at N=None", O, '        batch = batch.pack(N=N)\n', '        batch = batch.pack()\n',
     T + 'TestTheReleasedFormOnAUniformStart'),
    ('T1 removed', O, '        if int(np.shape(a)[-1]) != N:', '        if False:', T + 'TestTheReleasedFormOnAUniformStart'),
    ('T2 removed', O, '        if N is None:\n            raise TypeError', '        if False:\n            raise TypeError',
     T + 'TestTheReleasedFormOnAUniformStart'),
    ('_require_index_array accepts a tuple', U,
     "    elif isinstance(index, (tuple, list)) or not all(hasattr(index, a) for a in ('shape', 'ndim', 'dtype')):",
     "    elif not isinstance(index, (tuple, list)) and not all(hasattr(index, a) for a in ('shape', 'ndim', 'dtype')):",
     T + 'TestTheRefusals'),
    ('U7 removed', U, "    if isinstance(value, PackedVectors):\n        raise TypeError('%s: %s is one array",
     "    if False:\n        raise TypeError('%s: %s is one array", T + 'TestTheRefusals'),
    ('probe returns the bare array', U,
     '        return PackedVectors(ut3_sampling.ut3_probe(self.data, ww, order=order), self.shape)',
     '        return ut3_sampling.ut3_probe(self.data, ww, order=order)', T + 'TestEveryUniformMethod'),
    ('UT3Tangent.probe returns the bare array', M, '        return ut3.PackedVectors(z, self.shape)\n',
     '        return z\n', T + 'TestEveryUniformMethod'),
    ('the draw: the kind before the type', O,
     "        handed = _fitting.prepare_batch(drawn, x0, who, 'the batch a draw returned', check=False)   # the type first\n"
     "        _same_kind_and_order(batch, drawn, 'the batch a draw returned')                             # then the kind\n",
     "        _same_kind_and_order(batch, drawn, 'the batch a draw returned')\n"
     "        handed = _fitting.prepare_batch(drawn, x0, who, 'the batch a draw returned', check=False)\n",
     T + 'TestWhereABatchEnters'),
    ('LocalModel.batch the backend batch', P,
     '        return LeastSquaresBatch._from_data(b, tuple(self.frame.shape) if _is_uniform_frame(self.frame) else None)',
     '        return b', T + 'TestTheLocalModel'),
    # note §5.3's rows whose part-A sites part R rewrote (mutants_A.py's E3, E4, E5, E-checked-at-entry, U6, wrap-wrong
    # cannot find them on the final tree): the same mutations at the final sites (part R's closer)
    ('E3 removed (final site)', P, '    if sizes is not None and sizes[0] != tuple(x.shape):', '    if False:',
     T + 'TestWhereABatchEnters'),
    ('E4 removed (final site)', P, '    if sizes is not None and sizes[1] != x.N:', '    if False:',
     T + 'TestWhereABatchEnters'),
    ('E5 removed (final site)', P, "    if form == 'packed' and not uniform:", '    if False:',
     T + 'TestWhereABatchEnters'),
    ('a packed batch not checked at entry', P, '    if check:                                        # structural',
     '    if False:                                        # structural', T + 'TestTheFrontendBatch'),
    ('U6 removed (final site)', U, '        if scales.ndim != 2:', '        if False:', T + 'TestEveryUniformMethod'),
    ('probe wrapped with the wrong sizes', U,
     '        return PackedVectors(ut3_sampling.ut3_probe(self.data, ww, order=order), self.shape)',
     '        return PackedVectors(ut3_sampling.ut3_probe(self.data, ww, order=order), self.shape[::-1])',
     T + 'TestEveryUniformMethod'),
    # the fifth reviewer's Q1, Q2, Q5 (step R6, part R's closer)
    ('Q5: an old draw packed at N=None', O, '        return b if N is None else b.pack(N=N)\n',
     '        return b if N is None else b.pack()\n', T + 'TestTheReleasedFormOnAUniformStart'),
    ('Q5: the validation batch packed at N=None', O, '            val_batch = val_batch.pack(N=N)\n',
     '            val_batch = val_batch.pack()\n', T + 'TestTheReleasedFormOnAUniformStart'),
    ('Q1: the old batch packed before it is checked', O,
     '        batch.check(shape, stack_shape=stack)        #   start', '        pass                                         #   start',
     T + 'TestTheReleasedFormOnAUniformStart'),
    ('Q2: the apply Hessian reads the directions first', U,
     "        c = _require_no_edge(c, 'c', 'UniformTuckerTensorTrain.apply_corewise_hessian')\n"
     "        t3._check_core_directions(core_directions, uniform=True)\n",
     "        t3._check_core_directions(core_directions, uniform=True)\n"
     "        c = _require_no_edge(c, 'c', 'UniformTuckerTensorTrain.apply_corewise_hessian')\n",
     T + 'TestTheRefusals'),
    # O5 (step R5, part R's closer)
    ('O5: a PackedVectors told unpack_vectors', 't3toolbox/backend/packing.py',
     "    if type(value).__name__ == 'PackedVectors':\n", '    if False:\n',
     T + 'TestARaggedMethodGivenAPackedVectors'),
    ('O5: the held c not read on entry', 't3toolbox/backend/sampling_variables.py',
     "            if _per(name, kind) == 'mode' and packing._form(held[name]) != 'ragged':\n",
     '            if False:\n', T + 'TestARaggedMethodGivenAPackedVectors'),
    ('O5: the old form says one array of anything', O,
     "    if isinstance(value, ut3.PackedVectors):\n        return 'a PackedVectors (its .unpack() is the ragged form)'\n"
     "    return 'one array (packed)' if common.is_ndarray(value) else 'a %s' % type(value).__name__\n",
     "    return 'one array (packed)'\n", T + 'TestARaggedMethodGivenAPackedVectors'),
    ('O5: T3 removed', O, '        if not common.is_ndarray(a):\n', '        if False:\n',
     T + 'TestARaggedMethodGivenAPackedVectors'),
    # part T's review, minor 3 (part R's closer): a fit at a padded width
    ('the batch packs at its widths, not N', P, '        if N is None and ragged:', '        if ragged:',
     T + 'TestAFitAtAPaddedWidth'),
    ('O5: T4 removed (the plain kinds)', O,
     "        if kind == 'probe' and not isinstance(data, (tuple, list)):\n            if not common.is_ndarray(data):\n",
     "        if kind == 'probe' and not isinstance(data, (tuple, list)):\n            if False:\n",
     T + 'TestARaggedMethodGivenAPackedVectors'),
    # the second review round's finding 1 (step R8): newton_cg reads the validation batch's type before its kind
    ('the validation batch: the kind before the type', O,
     "        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')     # the type first\n"
     "        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')               # then the kind\n",
     "        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')\n"
     "        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')\n",
     T + 'TestWhereABatchEnters'),
]
for name, rel, old, new, test in MUTANTS:
    d = os.path.join(SCRATCH, 'mut')
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(ROOT, d, ignore=shutil.ignore_patterns('__pycache__', '.git'))
    p = os.path.join(d, rel)
    src = open(p).read()
    assert src.count(old) == 1, (name, src.count(old))
    open(p, 'w').write(src.replace(old, new))
    r = subprocess.run([PY, '-B', '-m', 'pytest', '-p', 'no:cacheprovider', '-q', test], cwd=d,
                       env=dict(os.environ, PYTHONPATH=d), capture_output=True, text=True)
    killed = any(l.startswith(('FAILED', 'SUBFAILED', 'ERROR')) for l in r.stdout.splitlines())
    print('%-45s %s  (%s)' % (name, 'killed' if killed else 'SURVIVED', r.stdout.strip().splitlines()[-1]))
shutil.rmtree(os.path.join(SCRATCH, 'mut'), ignore_errors=True)
