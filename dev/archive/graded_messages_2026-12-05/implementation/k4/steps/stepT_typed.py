"""K4 part T: ``tests/test_sampling_typed.py`` and ``tests/test_transposes_typed.py`` (2 + 2 nodes of the red list,
CALL-U). Each test runs one table of ragged and uniform functions on one sample (and residual) per row, shared by the
two layers and moved by the laws, so the conversion is at the uniform frontend's calls (the three frontend rows of
each table; the backend rows ``ut3_*``/``utv_*`` are K5's, unchanged): a ragged sample or probe residual is handed to
the method as ``PackedVectors.pack(value, N=max(SHAPE), order=...)`` (``_uframe`` and ``_upoint`` pad to the largest
mode size), input jets with the row's jet shape; the entries index stays the one array the tests stack for the uniform
rows (K3), an apply or entries ``c`` one array. A probe-type result of ``test_sampling_typed``'s rows is read back
with ``.unpack()``, the ragged tuple the method returned before, which the laws move as before.

    python3 -B stepT_typed.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

HELPERS = '''

def _pv(value, order=()):
    """A ragged sample or probe residual as the uniform frontend takes it (K4): a PackedVectors of ``max(SHAPE)``,
    the N of ``_uframe`` and ``_upoint``; one array (the entries index, an apply or entries ``c``) as given."""
    if isinstance(value, (tuple, list)):
        return ut3.PackedVectors.pack(value, N=max(SHAPE), order=order)
    return value


def _ragged(z):
    """A probe-type result of the uniform frontend read back ragged (``.unpack()``); anything else as it is."""
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z
'''

S = 'tests/test_sampling_typed.py'
t = F[S]
t = sub(t, """def _o(kind, order):
    return {} if kind == 'entries' else {'order': order}
""", """def _o(kind, order):
    return {} if kind == 'entries' else {'order': order}
""" + HELPERS)
t = sub(t, """        ('UniformTuckerTensorTrain.%s' % kind, 'point', None, lambda b, s, p: getattr(_upoint(b), kind)(s, **o)),
""", """        ('UniformTuckerTensorTrain.%s' % kind, 'point', None,
         lambda b, s, p: _ragged(getattr(_upoint(b), kind)(_pv(s, order), **o))),
""")
t = sub(t, """        ('UT3Tangent.%s' % kind, 'frame', 'variations',
         lambda b, s, p: getattr(ut3m.UT3Tangent(_uframe(b), _uvariations(p)), kind)(s, **o)),
""", """        ('UT3Tangent.%s' % kind, 'frame', 'variations',
         lambda b, s, p: _ragged(getattr(ut3m.UT3Tangent(_uframe(b), _uvariations(p)), kind)(_pv(s, order), **o))),
""")
t = sub(t, """        ('UniformTuckerTensorTrain.%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: getattr(_upoint(b), '%s_corewise_tangent' % kind)(s, _upoint(p).data[:2], **o)),
""", """        ('UniformTuckerTensorTrain.%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: _ragged(getattr(_upoint(b), '%s_corewise_tangent' % kind)(_pv(s, order), _upoint(p).data[:2],
                                                                                   **o))),
""")
F[S] = t

R = 'tests/test_transposes_typed.py'
t = F[R]
t = sub(t, """def _upoint(x):
    return ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x))
""", """def _upoint(x):
    return ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x))
""" + HELPERS.split('\n\n\ndef _ragged')[0] + '\n')
t = sub(t, """        ('UT3Tangent', 'frame',
         lambda b, s, c, dd: getattr(ut3m.UT3Tangent, '%s_transpose' % kind)(_uframe(b), s, c, **o).variations.data[:2],
         'packed'),
""", """        ('UT3Tangent', 'frame',
         lambda b, s, c, dd: getattr(ut3m.UT3Tangent, '%s_transpose' % kind)(_uframe(b), _pv(s, order), _pv(c),
                                                                             **o).variations.data[:2],
         'packed'),
""")
t = sub(t, """        ('UTT corewise transpose', 'point',
         lambda b, s, c, dd: getattr(_upoint(b), '%s_corewise_transpose' % kind)(s, c, **o), 'packed'),
        ('UTT corewise hessian', 'point',
         lambda b, s, c, dd: getattr(_upoint(b), '%s_corewise_hessian' % kind)(s, c, _upoint(dd).data[:2], **o),
         'packed'),
""", """        ('UTT corewise transpose', 'point',
         lambda b, s, c, dd: getattr(_upoint(b), '%s_corewise_transpose' % kind)(_pv(s, order), _pv(c), **o), 'packed'),
        ('UTT corewise hessian', 'point',
         lambda b, s, c, dd: getattr(_upoint(b), '%s_corewise_hessian' % kind)(_pv(s, order), _pv(c),
                                                                               _upoint(dd).data[:2], **o),
         'packed'),
""")
F[R] = t
F.write()
