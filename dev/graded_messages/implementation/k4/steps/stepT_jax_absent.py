"""K4 part T: ``tests/test_jax_absent.py`` (2 nodes of the red list, the design's EXPECT class: the subprocess
scripts' calls, converted in the script strings; part A's library runs the new forms, so they are converted here).

- ``_SCRIPT`` (``test_requests_for_jax_run_on_numpy_with_a_warning``, CALL-B): its backend batch goes to
  ``bopt.local_model`` (backend, kept) and to ``fitting.local_model`` (the frontend): by flow, the frontend call gets
  the frontend batch of the same members, ``fitting.LeastSquaresBatch(batch.kind, batch.order, batch.sample,
  batch.y)`` (a ragged point: not packed).
- ``_JETS_SCRIPT`` (``test_jets_the_checkers_and_data_preparation_run_without_jax``, CALL-U): the two calls of the
  uniform ``unscale_coordinates`` get ``ut3.PackedVectors.pack(scales, N=ux.N)``; the backend function and the
  ragged method keep the ragged scales.

    python3 -B stepT_jax_absent.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_jax_absent.py'
t = F[P]
t = sub(t, """model = fitting.local_model(t3m.MANIFOLD, oracle, batch, xe, hessian='exact')
""", """front = fitting.LeastSquaresBatch(batch.kind, batch.order, batch.sample, batch.y)   # the frontend's (K4)
model = fitting.local_model(t3m.MANIFOLD, oracle, front, xe, hessian='exact')
""")
t = sub(t, """    assert isinstance(ux.unscale_coordinates(scales).tucker_supercore, np.ndarray)
""", """    assert isinstance(ux.unscale_coordinates(ut3.PackedVectors.pack(scales, N=ux.N)).tucker_supercore, np.ndarray)
""")
t = sub(t, """    assert np.allclose(ux.unscale_coordinates(scales).to_dense(), x.unscale_coordinates(scales).to_dense())
""", """    assert np.allclose(ux.unscale_coordinates(ut3.PackedVectors.pack(scales, N=ux.N)).to_dense(),
                       x.unscale_coordinates(scales).to_dense())
""")
F[P] = t
F.write()
