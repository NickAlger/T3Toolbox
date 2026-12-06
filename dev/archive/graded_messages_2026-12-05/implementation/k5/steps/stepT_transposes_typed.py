"""K5 part T: ``tests/test_transposes_typed.py`` (2 nodes of the red list, ENG: ``TestTheInputLaw.test_all_42`` and
``TestTheJetLaw.test_the_24_with_jets``, whose table's three backend uniform rows, ``utv``, ``ut3 corewise
transpose``, ``ut3 corewise hessian``, hand the twins the ragged sample and a ragged probe ``c``).

The table's backend uniform rows pack the sample and ``c`` at the call (``_packed``: ``packing.pack_vectors`` to
``max(SHAPE)``, the N of ``_uframe`` and ``_upoint``, ``len_P=len(order)`` for the sample, none for ``c``; the
entries index, an apply or entries ``c`` as given). Their outputs are blocks, packed already: unchanged. The ragged
rows and the frontend rows (``_pv``, K4's) are unchanged.

    python3 -B stepT_transposes_typed.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_transposes_typed.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.ut3_sampling as ut3s
""", """import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ut3_sampling as ut3s
""")
t = sub(t, """        return ut3.PackedVectors.pack(value, N=max(SHAPE), order=order)
    return value


def families(kind, order):
""", """        return ut3.PackedVectors.pack(value, N=max(SHAPE), order=order)
    return value


def _packed(value, order=()):
    \"\"\"A ragged sample or probe residual as the uniform backend takes it (K5): one array packed to ``max(SHAPE)``, the
    N of ``_uframe`` and ``_upoint``; one array (the entries index, an apply or entries ``c``) as given.\"\"\"
    if isinstance(value, (tuple, list)):
        return packing.pack_vectors(value, N=max(SHAPE), len_P=len(order))
    return value


def families(kind, order):
""")
t = sub(t, """        ('utv', 'frame', lambda b, s, c, dd: getattr(utvs, 'utv_%s_transpose' % kind)(_uframe(b).data, s, c, **o)[:2],
         'packed'),
        ('ut3 corewise transpose', 'point',
         lambda b, s, c, dd: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(_upoint(b).data, s, c, **o), 'packed'),
        ('ut3 corewise hessian', 'point',
         lambda b, s, c, dd: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(_upoint(b).data, s, c,
                                                                            _upoint(dd).data[:2], **o), 'packed'),
""", """        ('utv', 'frame',
         lambda b, s, c, dd: getattr(utvs, 'utv_%s_transpose' % kind)(_uframe(b).data, _packed(s, order), _packed(c),
                                                                       **o)[:2],
         'packed'),
        ('ut3 corewise transpose', 'point',
         lambda b, s, c, dd: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(_upoint(b).data, _packed(s, order),
                                                                              _packed(c), **o), 'packed'),
        ('ut3 corewise hessian', 'point',
         lambda b, s, c, dd: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(_upoint(b).data, _packed(s, order),
                                                                            _packed(c), _upoint(dd).data[:2], **o),
         'packed'),
""")
F[P] = t
F.write()
