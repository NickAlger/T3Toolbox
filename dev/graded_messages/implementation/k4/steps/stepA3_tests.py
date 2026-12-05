"""K4 part A, step A3's test conversions: the tests that step A3 turns red, measured by a run of the files that use
the batch name with backend calls (build notes §2). Each conversion keeps the test's subject:

- ``test_least_squares_oracle::TestTheOracle::test_reachable_from_the_frontend`` (EXPECT, the class identity): each
  tier has its batch class; the frontend batch's ``.data`` is the backend's.
- ``test_optimizers_frontend::TestFrontendHeadsAndKeywords`` (two tests calling the private ``_setup``): ``who`` passed.
- ``test_optimizers_frontend::TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point``
  (EXPECT, a hand-built packed batch): by flow, the array-sample batch and the packed batch are backend batches (what
  they were: the name was the backend class), ``pack_batch`` takes ``.data``, the mock is on the backend ``check``
  (which a ragged frontend batch reaches through its ``.data``), ``who`` passed.
- ``test_optimizers_frontend::...::test_a_user_batch_without_a_draw`` (a user's batch type made by subclassing the
  batch name): the stub subclasses the backend class, what it subclassed before.
- ``test_aligned_padded_frame_frontend::...::test_newton_cg_padded_from`` (a frontend batch handed to backend calls):
  the backend calls take ``batch.data``.

    python3 -B stepA3_tests.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

L = 'tests/test_least_squares_oracle.py'
F[L] = sub(F[L], """        self.assertIs(fitting.LeastSquaresBatch, LeastSquaresBatch)
""", """        self.assertIsNot(fitting.LeastSquaresBatch, LeastSquaresBatch)              # each tier has its batch class
        front = fitting.LeastSquaresBatch('apply', (), [np.ones((2, 3)), np.ones((2, 4))], np.zeros(2))
        self.assertIs(type(front.data), LeastSquaresBatch)                            # the frontend hands over .data
""", 'reachable')

O = 'tests/test_optimizers_frontend.py'
o = F[O]
o = sub(o, "        sm = topt._setup(t3m.MANIFOLD, self.batch, x0)\n",
        "        sm = topt._setup(t3m.MANIFOLD, self.batch, x0, 'newton_cg')\n")
o = sub(o, "        sc = topt._setup(t3m.COREWISE, self.batch, x0)\n",
        "        sc = topt._setup(t3m.COREWISE, self.batch, x0, 'newton_cg')\n")
o = sub(o, "        s = topt._setup(t3m.MANIFOLD, self.batch, self.x0)\n",
        "        s = topt._setup(t3m.MANIFOLD, self.batch, self.x0, 'newton_cg')\n")
o = sub(o, """        from t3toolbox.fitting import LeastSquaresBatch, LeastSquaresOracle
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        ww4 = [np.random.randn(20, 4) for _ in range(3)]
        x4 = t3.TuckerTensorTrain.randn((4, 4, 4), (2, 2, 2), (1, 2, 2, 1))
        array_sample = LeastSquaresBatch('apply', (), np.stack(ww4), np.zeros(20))   # an ndarray sample, ragged point
        packed = ufit.pack_batch(self.batch, ux.N)
""", """        from t3toolbox.backend.fitting import LeastSquaresBatch                 # the checker a batch reaches
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        ww4 = [np.random.randn(20, 4) for _ in range(3)]
        x4 = t3.TuckerTensorTrain.randn((4, 4, 4), (2, 2, 2), (1, 2, 2, 1))
        array_sample = LeastSquaresBatch('apply', (), np.stack(ww4), np.zeros(20))   # an ndarray sample, ragged point
        packed = ufit.pack_batch(self.batch.data, ux.N)
""")
o = sub(o, "                    out = fitting.prepare_batch(batch, x)\n",
        "                    out = fitting.prepare_batch(batch, x, 'newton_cg')\n")
o = sub(o, "            fitting.prepare_batch(self.batch, ux, check=False)      # a draw's batch: packed only\n",
        "            fitting.prepare_batch(self.batch, ux, 'newton_cg', check=False)      # a draw's batch: packed only\n")
o = sub(o, """    from t3toolbox.fitting import LeastSquaresBatch
    return dc_.dataclass(frozen=True, eq=False, init=False)(type(name, (LeastSquaresBatch,), fields))
""", """    from t3toolbox.backend.fitting import LeastSquaresBatch                     # a user's own batch type
    return dc_.dataclass(frozen=True, eq=False, init=False)(type(name, (LeastSquaresBatch,), fields))
""")
F[O] = o

A = 'tests/test_aligned_padded_frame_frontend.py'
a = F[A]
a = sub(a, "                    geom, cores, bbatch = bgeo.ManifoldGeometryOps(), start.data, batch\n",
        "                    geom, cores, bbatch = bgeo.ManifoldGeometryOps(), start.data, batch.data\n")
a = sub(a, "                    cores, bbatch = start.data[:2], uniform_fitting.pack_batch(batch, start.N)\n",
        "                    cores, bbatch = start.data[:2], uniform_fitting.pack_batch(batch.data, start.N)\n")
F[A] = a
F.write()
