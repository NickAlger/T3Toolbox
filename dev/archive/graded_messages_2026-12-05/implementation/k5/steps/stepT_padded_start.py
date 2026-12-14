"""K5 part T: ``tests/backend/test_padded_start.py`` (1 node of the red list, ENG:
``TestThePaddedFrameCenters.test_consistent_and_reproducing_x0``, whose engine call on the uniform frame takes the
ragged ``ww`` that the dense reference also reads).

The uniform layer's engine call gets ``ww`` packed at the call, to the frame's own ``N`` (``frame[0].shape[-1]``,
the down store's edge); its result is read on the real modes as before.

    python3 -B stepT_padded_start.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/backend/test_padded_start.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ufv_masking as umasking
import t3toolbox.backend.probing as probing
""", """import t3toolbox.backend.ufv_masking as umasking
import t3toolbox.backend.packing as packing
import t3toolbox.backend.probing as probing
""")
t = sub(t, """                        (z,) = sv.sampling_variables('probe', frame, ww, ('z',), Vc=centers[0])
""", """                        sample = ww if layer == 'ragged' else packing.pack_vectors(ww, N=frame[0].shape[-1])
                        (z,) = sv.sampling_variables('probe', frame, sample, ('z',), Vc=centers[0])
""")
F[P] = t
F.write()
