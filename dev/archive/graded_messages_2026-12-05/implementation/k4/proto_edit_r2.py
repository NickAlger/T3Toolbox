#!/usr/bin/env python3
"""K4 prototype, round 2 (decision 120): run after proto_edit.py and proto_edit_r1.py on the same TREE.

    python3 proto_edit_r2.py TREE [--shim]

Adds the frontend batch's ``unpack()`` (the inverse of ``pack``) and E5's words naming it. With ``--shim``, also
instruments the two refusers of the uniform frontend (``_require_packed``, ``_require_index_array``) and the
frontend batch's member reader to append the current test node to ``$K4_SHIM_LOG`` whenever they raise a TypeError:
the scan of F14 (tests green on the prototype whose expected TypeError is now the container refusal).
"""
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
SHIM = '--shim' in sys.argv


def sub(text, old, new):
    assert text.count(old) == 1, old[:120]
    return text.replace(old, new)


p = os.path.join(ROOT, 't3toolbox/fitting.py')
t = open(p).read()
UNPACK = '''    def unpack(self) -> 'LeastSquaresBatch':
        if self._form() != 'packed':
            raise TypeError('t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already')
        def ragged(name, value):
            if isinstance(value, ut3.PackedVectors):
                return value.unpack()
            if self.kind == 'entries' and name == 'sample' and value is not None:
                return packing_unpack_index(value)
            return value
        return LeastSquaresBatch(self.kind, self.order, ragged('sample', self.sample), ragged('y', self.y),
                                 block_weight=self.block_weight, full_weight=ragged('full_weight', self.full_weight),
                                 minibatch_scale=self.minibatch_scale, drawn_indices=self.drawn_indices)

    def take(self, indices) -> 'LeastSquaresBatch':
'''
t = sub(t, "    def take(self, indices) -> 'LeastSquaresBatch':\n", UNPACK)
t = sub(t, 'from t3toolbox.backend.fitting import LeastSquaresOracle   # one oracle class for both tiers\n',
        'from t3toolbox.backend.fitting import LeastSquaresOracle   # one oracle class for both tiers\n'
        'from t3toolbox.backend.packing import unpack_index as packing_unpack_index\n')
t = sub(t, "            raise TypeError('a TuckerTensorTrain takes a ragged batch; this one is packed (for a '\n"
           "                            'UniformTuckerTensorTrain)')",
        "            raise TypeError('a TuckerTensorTrain takes a ragged batch; the batch is packed (for a '\n"
        "                            'UniformTuckerTensorTrain): batch.unpack() is the ragged batch')")
open(p, 'w').write(t)

if SHIM:
    WRAPPER = """

def _k4_shim_wrap(fn, what):
    import functools as _ft
    import os as _os

    @_ft.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TypeError as exc:
            log = _os.environ.get('K4_SHIM_LOG')
            if log:
                with open(log, 'a') as f:
                    f.write('%s\\t%s\\t%s\\n' % (_os.environ.get('PYTEST_CURRENT_TEST', '?'), what, str(exc)[:90]))
            raise
    return wrapped
"""
    for rel, names in (('t3toolbox/uniform_tucker_tensor_train.py', ('_require_packed', '_require_index_array')),
                       ('t3toolbox/fitting.py', ('prepare_batch', '_member_form'))):
        p = os.path.join(ROOT, rel)
        t = open(p).read() + WRAPPER + ''.join("%s = _k4_shim_wrap(%s, '%s')\n" % (n, n, n) for n in names)
        open(p, 'w').write(t)
print('proto_edit_r2: done%s' % (' (with the shim)' if SHIM else ''))
