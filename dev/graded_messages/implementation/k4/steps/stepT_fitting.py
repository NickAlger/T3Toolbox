"""K4 part T: ``tests/test_fitting.py`` (25 nodes of the red list: 22 CALL-B, 3 PACK).

- CALL-B (22): ``_model`` and ``_pair`` build their batch with ``F.old_vocabulary`` (a backend batch) and hand it to
  ``fitting.local_model``; by flow, the frontend call gets ``F.frontend_batch(batch, x)`` (``stepT_fits.py``: the
  frontend batch of the same members, packed to ``x.N`` for a uniform point), and ``_pair``'s backend twin keeps the
  backend batch (``_backend_model`` packs it with ``pack_batch``, as before).
- PACK (3): a ragged frontend batch handed to a uniform point gets ``batch.pack(N=x.N)`` at the uniform call
  (``TestLocalModel::test_uniform_regularizer``, ``TestUniformBackendGeometryFromFrame::
  test_from_frame_is_from_point_without_the_orthogonalization``: the same batch also goes to the ragged twin, which
  keeps it; ``TestUniformLayerLocalModel::test_same_frame_guard``).

    python3 -B stepT_fitting.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_fitting.py'
t = F[P]
t = sub(t, """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, oracle, batch, x, **kw)
""", """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, oracle, F.frontend_batch(batch, x), x, **kw)
""")
t = sub(t, """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return (fitting.local_model(geometry, oracle, batch, x, **kw),
""", """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return (fitting.local_model(geometry, oracle, F.frontend_batch(batch, x), x, **kw),
""")
t = sub(t, """                um = fitting.local_model(ug, oracle, batch, Xu, regularizer=R)
""", """                um = fitting.local_model(ug, oracle, batch.pack(N=Xu.N), Xu, regularizer=R)
""")
t = sub(t, """        m = fitting.local_model(ut3m.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch, x)
        p_other = ut3m.UNIFORM_MANIFOLD.randn(ut3m.UNIFORM_MANIFOLD.frame(other))
""", """        m = fitting.local_model(ut3m.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch.pack(N=x.N), x)
        p_other = ut3m.UNIFORM_MANIFOLD.randn(ut3m.UNIFORM_MANIFOLD.frame(other))
""")
t = sub(t, """                    m = fitting.local_model(geom, oracle, batch, x)
                self.assertEqual(spy.call_count, 1)                           # the frame's, and no other
""", """                    m = fitting.local_model(geom, oracle, batch.pack(N=x.N), x)
                self.assertEqual(spy.call_count, 1)                           # the frame's, and no other
""")
F[P] = t
F.write()
