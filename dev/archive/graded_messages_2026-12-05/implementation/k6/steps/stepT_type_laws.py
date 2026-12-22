"""K6 part T: ``tests/test_type_laws.py``, ``TestRescalings``: two tests looping over ``kind`` in ``probe``, ``apply``
(paired with the forward map); each reads the kind-first rescaling from a dict keyed by the kind, once for the
module beside its ``ORDERS`` (inline they pass 120 columns).

    python3 -B stepT_type_laws.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_type_laws.py'
t = F[P]
t = sub(t, """ORDERS = {(2,): (0.7,), (1, 1): (0.7, 1.9), (2, 1): (0.7, 1.9)}
""", """ORDERS = {(2,): (0.7,), (1, 1): (0.7, 1.9), (2, 1): (0.7, 1.9)}
RESCALE_DIRECTION = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
RESCALE_COORDINATES = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
""")
t = sub(t, """                moved_sample, moved_y = prep.rescale_direction(kind, order, sample, z, ell)
""", """                moved_sample, moved_y = RESCALE_DIRECTION[kind](order, sample, z, ell)
""")
t = sub(t, """                moved_sample, moved_y = prep.rescale_coordinates(kind, order, sample, z, law.deltas)
""", """                moved_sample, moved_y = RESCALE_COORDINATES[kind](order, sample, z, law.deltas)
""")
F[P] = t
F.write()
