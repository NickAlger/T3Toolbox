"""K5 part T: ``tests/test_jax_absent.py`` (1 node of the red list, SC:
``TestJaxAbsentPolicy.test_jets_the_checkers_and_data_preparation_run_without_jax``, whose subprocess script
``_JETS_SCRIPT`` hands ``prep.ut3_unscale_coordinates`` the ragged scales; outside the ``ast`` scan).

The script's backend call gets the scales packed to ``ux.N`` (``packing``, imported by the script already); the
ragged calls and the method's row (a ``PackedVectors``, K4's) are unchanged.

    python3 -B stepT_jax_absent.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_jax_absent.py'
t = F[P]
t = sub(t, """    on_numpy(prep.ut3_unscale_coordinates(ux.data, scales)[:2])
""", """    on_numpy(prep.ut3_unscale_coordinates(ux.data, packing.pack_vectors(scales, N=ux.N))[:2])
""")
F[P] = t
F.write()
