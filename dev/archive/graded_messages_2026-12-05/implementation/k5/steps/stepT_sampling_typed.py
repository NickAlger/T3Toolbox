"""K5 part T: ``tests/test_sampling_typed.py`` (2 nodes of the red list, ENG: ``TestTheForwardsAndTangents``'
``test_the_input_law_on_all_36`` and ``test_the_jet_law_on_the_24_with_jets``, whose table's three backend uniform
rows, ``ut3_<kind>``, ``utv_<kind>``, ``ut3_<kind>_corewise_tangent``, hand the twins the ragged sample).

The table's backend uniform rows pack the sample at the call (``_packed``: ``packing.pack_vectors`` to
``max(SHAPE)``, the N of ``_uframe`` and ``_upoint``, ``len_P=len(order)``; the entries index, packed by the test
already, as given) and read a probe result back ragged (``_unpacked``: ``packing.unpack_vectors`` with the mode sizes
``SHAPE``, what the mirror gave): the laws compare the same arrays as before. The sample stays ragged for the ragged
rows and for the frontend rows (``_pv``, K4's).

    python3 -B stepT_sampling_typed.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_typed.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.ut3_sampling as ut3s
""", """import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ut3_sampling as ut3s
""")
t = sub(t, """def _ragged(z):
    \"\"\"A probe-type result of the uniform frontend read back ragged (``.unpack()``); anything else as it is.\"\"\"
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z
""", """def _ragged(z):
    \"\"\"A probe-type result of the uniform frontend read back ragged (``.unpack()``); anything else as it is.\"\"\"
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z


def _packed(value, order=()):
    \"\"\"A ragged sample as the uniform backend takes it (K5): one array packed to ``max(SHAPE)``, the N of ``_uframe``
    and ``_upoint``; one array (the entries index) as given.\"\"\"
    if isinstance(value, (tuple, list)):
        return packing.pack_vectors(value, N=max(SHAPE), len_P=len(order))
    return value


def _unpacked(kind, z):
    \"\"\"A uniform backend function's probe-type result read back ragged (``packing.unpack_vectors`` with the mode
    sizes); an apply or entries result as it is.\"\"\"
    return packing.unpack_vectors(z, SHAPE) if kind == 'probe' else z
""")
t = sub(t, """        ('ut3_%s' % kind, 'point', None, lambda b, s, p: getattr(ut3s, 'ut3_%s' % kind)(_upoint(b).data, s, **o)),
""", """        ('ut3_%s' % kind, 'point', None,
         lambda b, s, p: _unpacked(kind, getattr(ut3s, 'ut3_%s' % kind)(_upoint(b).data, _packed(s, order), **o))),
""")
t = sub(t, """         lambda b, s, p: getattr(utvs, 'utv_%s' % kind)(_uframe(b).data, _uvariations(p).data, s, **o)),
""", """         lambda b, s, p: _unpacked(kind, getattr(utvs, 'utv_%s' % kind)(_uframe(b).data, _uvariations(p).data,
                                                                         _packed(s, order), **o))),
""")
t = sub(t, """         lambda b, s, p: getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(_upoint(b).data, s, _upoint(p).data[:2], **o)),
""", """         lambda b, s, p: _unpacked(kind, getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(
             _upoint(b).data, _packed(s, order), _upoint(p).data[:2], **o))),
""")
F[P] = t
F.write()
