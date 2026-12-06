"""K5 part T: ``tests/test_data_preparation.py`` (2 nodes of the red list, SC: ``TestUniformUnscaleCoordinates``'
``test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_the_padding`` and
``test_the_method_equals_the_function_and_the_ragged_method`` hand ``ut3_unscale_coordinates`` the ragged scales that
the ragged reference also reads).

The backend calls get ``self.scales`` packed at the call, to the tensor's ``N`` (``data[0].shape[-1]``,
``ux.N``); the ragged references and the method's row (a ``PackedVectors``, K4's) are unchanged. Not converted, left
for part R: ``test_packed_scales_are_the_ragged_ones`` (its packed scales are the form already; what it pins, the rank
padding passed through, is what K5 changes: the design's part R).

    python3 -B stepT_data_preparation.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_data_preparation.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.jets as jets
import t3toolbox.backend.probing as probing
""", """import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.probing as probing
""")
t = sub(t, """                given = _corrupt(data, self.rng) if garbage else data
                out = prep.ut3_unscale_coordinates(given, self.scales)
                with self.subTest(case=label, garbage=garbage):
                    # prong 1: the represented tensor is the ragged one
""", """                given = _corrupt(data, self.rng) if garbage else data
                out = prep.ut3_unscale_coordinates(given, packing.pack_vectors(self.scales, N=data[0].shape[-1]))
                with self.subTest(case=label, garbage=garbage):
                    # prong 1: the represented tensor is the ragged one
""")
t = sub(t, """            from_function = prep.ut3_unscale_coordinates(ux.data, self.scales)
""", """            from_function = prep.ut3_unscale_coordinates(ux.data, packing.pack_vectors(self.scales, N=ux.N))
""")
F[P] = t
F.write()
