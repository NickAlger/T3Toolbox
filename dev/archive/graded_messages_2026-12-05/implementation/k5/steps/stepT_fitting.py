"""K5 part T: ``tests/test_fitting.py`` (2 nodes of the red list, PB: ``TestUniformLayerLocalModel.
test_matches_backend_local_model`` and ``TestExactLocalModel.test_plain_kinds_match_the_backend_exact_local_model``,
their entries rows: ``_backend_model`` packs a batch whose index is one array already).

- ``_backend_model``: the batch is packed for a uniform ``x`` when its sample is ragged; a batch whose sample is one
  array (an entries index ``(d,) + W``) is handed over as it is (``_fits.frontend_batch``'s rule; on today's library
  the same batch).

    python3 -B stepT_fitting.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_fitting.py'
t = F[P]
t = sub(t, """    '''The backend twin of ``fitting.local_model(geometry, oracle, batch, x, **kw)``, built here from the backend pieces
    (the batch packed for a uniform ``x``).'''
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        batch = ufit.pack_batch(batch, x.N)
""", """    '''The backend twin of ``fitting.local_model(geometry, oracle, batch, x, **kw)``, built here from the backend pieces
    (the batch packed for a uniform ``x`` when its sample is ragged; an entries index given as one array is packed
    already).'''
    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        batch = ufit.pack_batch(batch, x.N)
""")
F[P] = t
F.write()
