"""K4 part T: ``tests/test_sharing.py`` (1 node of the red list, PACK:
``TestUniformSharedGeometry::test_model_invariants_match_ragged``). The file's helper ``_apply_model(geometry, x, ww,
y)`` makes a ragged frontend batch and hands it to ``fitting.local_model`` at a ragged or a uniform ``x`` (the same
``ww`` and ``y`` for both layers); by flow, the helper packs the batch to ``x.N`` for a uniform ``x``
(``batch.pack(N=x.N)``, what the frontend did with it before), so every caller keeps its call.

    python3 -B stepT_sharing.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sharing.py'
F[P] = sub(F[P], """    '''The local model of the plain apply fit of the data ``y`` at ``x`` (``fitting.local_model``).'''
    return fitting.local_model(geometry, fitting.LeastSquaresOracle(), fitting.LeastSquaresBatch('apply', (), ww, y), x,
                               **kw)
""", """    '''The local model of the plain apply fit of the data ``y`` at ``x`` (``fitting.local_model``; the batch packed to
    ``x.N`` for a uniform ``x``).'''
    batch = fitting.LeastSquaresBatch('apply', (), ww, y)
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        batch = batch.pack(N=x.N)
    return fitting.local_model(geometry, fitting.LeastSquaresOracle(), batch, x, **kw)
""")
F.write()
