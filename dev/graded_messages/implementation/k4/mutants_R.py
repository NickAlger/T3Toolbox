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
