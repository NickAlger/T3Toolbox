"""K4 part T: ``tests/test_aligned_padded_frame_frontend.py`` (1 node of the red list, PACK:
``TestTwinsAreTheirBackendCalls::test_newton_cg_padded_from``; part A gave its backend calls ``batch.data``). The
ragged frontend batch goes to the frontend ``newton_cg`` at a ragged and a uniform start: at the uniform call it is
packed to the start's ``N`` (``batch.pack(N=start.N)``, what the frontend did with it before); the backend twin keeps
``pack_batch(batch.data, start.N)``.

    python3 -B stepT_aligned_padded_frame_frontend.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_aligned_padded_frame_frontend.py'
F[P] = sub(F[P], """                oracle, batch = LeastSquaresOracle(), LeastSquaresBatch('probe', (), ww, data)
                _, front = topt.newton_cg(geometry, oracle, batch, start, max_newton=3, padded_from=old,
                                          padded_max_passes=4)
""", """                oracle, batch = LeastSquaresOracle(), LeastSquaresBatch('probe', (), ww, data)
                fbatch = batch if layer == 'ragged' else batch.pack(N=start.N)      # a uniform start: packed
                _, front = topt.newton_cg(geometry, oracle, fbatch, start, max_newton=3, padded_from=old,
                                          padded_max_passes=4)
""")
F.write()
