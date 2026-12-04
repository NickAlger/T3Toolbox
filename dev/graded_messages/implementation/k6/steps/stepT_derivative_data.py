"""K6 part T: ``tests/_derivative_data.py``, the shared helper of the derivative fits (``_scale``, reached from
``forward``, ``tangent_transpose`` and ``corewise_transpose``, whose ``kind`` is the merged method's: ``'probe'`` or
``'apply'``, the entries kind being the apply kind at the one-hot jet, ``_jet``).

``jets.taylor_to_derivatives(kind, (n,), value)`` reads the kind-first converter from a dict keyed by ``kind``:
``'probe'`` -> ``jets.probe_taylor_to_derivatives``, ``'apply'`` -> ``jets.apply_taylor_to_derivatives``.

    python3 -B stepT_derivative_data.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/_derivative_data.py'
t = F[P]
t = sub(t, """    return jets.taylor_to_derivatives(kind, (n,), value)
""", """    return {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[kind]((n,), value)
""")
F[P] = t
F.write()
