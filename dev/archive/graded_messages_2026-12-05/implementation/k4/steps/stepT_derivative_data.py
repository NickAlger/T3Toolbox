"""K4 part T: the test harness ``tests/_derivative_data.py`` (shared by both layers; the call is converted, not the
object). Its three functions call a merged sampling method of the object they are given with the input jet of a line
(and a transpose with a residual). The samples are made by the callers and shared with the ragged layer, so they keep
their form; where the object is uniform (a ``UniformTuckerTensorTrain``, a ``UT3Tangent``, or the ``UT3Tangent``
transposes at a ``UT3Frame``), the harness hands the method a ragged per-mode value in the new form,
``PackedVectors.pack(value, N=<the object's N>)`` (input jets with ``order=(n,)``, as the method's refusal names the
fix), and reads a probe-type result back with ``.unpack()``, the tuple the uniform method returned for a ragged sample
before. The same numbers reach the same comparisons. **One bare packed array is passed on as given** (the old packed
form, which the harness's docstring keeps): wrapping it here would turn a caller's test of that old form (the mirroring
tests of ``backend/test_uniform_fitting``) into a test of the harness; such a caller is converted where it makes the
array, or left for part R.

    python3 -B stepT_derivative_data.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
D = 'tests/_derivative_data.py'
t = F[D]
t = sub(t, """This serves the tests that still fit with the old call form of the frontend optimizers and the tests written in
derivative coordinates. The plan's prescription, section 5.3, P13.
\"\"\"
import math

import numpy as np

import t3toolbox.backend.jets as jets
import t3toolbox.backend.ut3_operations as ut3o
""", """This serves the tests that still fit with the old call form of the frontend optimizers and the tests written in
derivative coordinates. The plan's prescription, section 5.3, P13.

On a uniform object the merged method takes a ``PackedVectors`` (K4): a ragged sample or residual is packed to the
object's ``N`` and a probe-type result is read back ragged; one packed array is passed on as given (the old form).
\"\"\"
import math

import numpy as np

import t3toolbox.backend.jets as jets
import t3toolbox.backend.ut3_operations as ut3o
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.uniform_tucker_tensor_train as ut3
""")
t = sub(t, """def forward(obj, kind, sample, pp, order):
    \"\"\"``obj.<kind>_derivatives(sample, pp, order)``, for any of the four classes.\"\"\"
    method, jet = _jet(kind, sample, pp, obj.shape)
    return _scale(method, order, getattr(obj, method)(jet, (order,)))
""", """def _packed(value, N, order=()):
    \"\"\"A per-mode value for a uniform method: ragged, ``PackedVectors.pack(value, N=N, order=order)``; anything
    else (one packed array, the old form) as given.\"\"\"
    if isinstance(value, (tuple, list)):
        return ut3.PackedVectors.pack(value, N=N, order=order)
    return value


def _ragged(z):
    \"\"\"A uniform method's probe-type result for a ragged sample read back ragged (``.unpack()``); anything else as
    it is.\"\"\"
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z


def forward(obj, kind, sample, pp, order):
    \"\"\"``obj.<kind>_derivatives(sample, pp, order)``, for any of the four classes.\"\"\"
    method, jet = _jet(kind, sample, pp, obj.shape)
    if isinstance(obj, ut3.UniformTuckerTensorTrain) or isinstance(obj, ut3m.UT3Tangent):
        N = obj.N if isinstance(obj, ut3.UniformTuckerTensorTrain) else obj.frame.N
        return _scale(method, order, _ragged(getattr(obj, method)(_packed(jet, N, (order,)), (order,))))
    return _scale(method, order, getattr(obj, method)(jet, (order,)))
""")
t = sub(t, """    method, jet = _jet(kind, sample, pp, frame.shape)
    return getattr(cls, method + '_transpose')(frame, jet, _scale(method, order, residual), (order,),
                                               sum_over_samples=sum_over_probes)
""", """    method, jet = _jet(kind, sample, pp, frame.shape)
    c = _scale(method, order, residual)
    if cls is ut3m.UT3Tangent:
        jet, c = _packed(jet, frame.N, (order,)), _packed(c, frame.N)
    return getattr(cls, method + '_transpose')(frame, jet, c, (order,), sum_over_samples=sum_over_probes)
""")
t = sub(t, """    method, jet = _jet(kind, sample, pp, x.shape)
    return getattr(x, method + '_corewise_transpose')(jet, _scale(method, order, residual), (order,),
                                                      sum_over_samples=sum_over_probes)
""", """    method, jet = _jet(kind, sample, pp, x.shape)
    c = _scale(method, order, residual)
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        jet, c = _packed(jet, x.N, (order,)), _packed(c, x.N)
    return getattr(x, method + '_corewise_transpose')(jet, c, (order,), sum_over_samples=sum_over_probes)
""")
F[D] = t
F.write()
