"""K4 part T: ``tests/test_uniform_probing.py`` (30 nodes of the red list, CALL-U). Every sample and residual of the
file is shared by the uniform call and the ragged one it is compared with, so each is converted at the uniform call:
``ut3.PackedVectors.pack(ww, N=<the object's N>)`` (the tangent's ``v.frame.N``, the point's ``xu.N``: the forced
padding is N = 8), a probe residual ``c`` likewise; a probe result read back with ``.unpack()``, the tuple the method
returned for a ragged sample before, so the same numbers reach the same comparisons. The entries index is one array
already (unchanged). The derivative tests go through ``tests/_derivative_data.py`` (``stepT_derivative_data.py``).
``TestTransposeOutputHygiene`` calls the backend functions (K5's), unchanged.

    python3 -B stepT_uniform_probing.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_uniform_probing.py'
t = F[P]

# TestUT3TangentForward: the checkers (test_probe, test_apply, test_no_probe_stack)
t = sub(t, """    def _check_probe(self, v, ww, W):
        zz = v.probe(ww)
""", """    def _check_probe(self, v, ww, W):
        zz = v.probe(ut3.PackedVectors.pack(ww, N=v.frame.N)).unpack()
""")
t = sub(t, """        aa = np.asarray(v.apply(ww))
        nW = int(np.prod(W)) if W else 1
        for i, leaf in enumerate(self._leaves(v)):
            u = aa.reshape((nW, -1))[:, i]
""", """        aa = np.asarray(v.apply(ut3.PackedVectors.pack(ww, N=v.frame.N)))
        nW = int(np.prod(W)) if W else 1
        for i, leaf in enumerate(self._leaves(v)):
            u = aa.reshape((nW, -1))[:, i]
""")

# TestUT3TangentTranspose
t = sub(t, """    def test_probe_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: v.probe(ww),
                              lambda r: ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: v.probe(ww),
                          lambda r: ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r))
""", """    def test_probe_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self._adjoint(v, lambda: v.probe(pw).unpack(),
                              lambda r: ut3m.UT3Tangent.probe_transpose(
                                  v.frame, pw, c=ut3.PackedVectors.pack(r, N=v.frame.N)))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
            self._adjoint(v, lambda: v.probe(pw).unpack(),
                          lambda r: ut3m.UT3Tangent.probe_transpose(
                              v.frame, pw, c=ut3.PackedVectors.pack(r, N=v.frame.N)))
""")
t = sub(t, """    def test_apply_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: v.apply(ww),
                              lambda r: ut3m.UT3Tangent.apply_transpose(v.frame, ww, c=r))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: v.apply(ww),
                          lambda r: ut3m.UT3Tangent.apply_transpose(v.frame, ww, c=r))
""", """    def test_apply_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self._adjoint(v, lambda: v.apply(pw),
                              lambda r: ut3m.UT3Tangent.apply_transpose(v.frame, pw, c=r))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
            self._adjoint(v, lambda: v.apply(pw),
                          lambda r: ut3m.UT3Tangent.apply_transpose(v.frame, pw, c=r))
""")
t = sub(t, """                v = _uniform_tangent(C, K)
                zz = v.probe(ww)
                r = [np.random.randn(*z.shape) for z in zz]
                kept = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r, sum_over_samples=False)    # stack W+K+C
                summ = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r)     # stack K+C
""", """                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                zz = v.probe(pw).unpack()
                r = [np.random.randn(*z.shape) for z in zz]
                pr = ut3.PackedVectors.pack(r, N=v.frame.N)
                kept = ut3m.UT3Tangent.probe_transpose(v.frame, pw, c=pr, sum_over_samples=False)    # stack W+K+C
                summ = ut3m.UT3Tangent.probe_transpose(v.frame, pw, c=pr)     # stack K+C
""")
t = sub(t, """        v = _uniform_tangent((), ())
        r = [np.random.randn(*z.shape) for z in v.probe(ww)]
        JTr = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r)
""", """        v = _uniform_tangent((), ())
        pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
        r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
        JTr = ut3m.UT3Tangent.probe_transpose(v.frame, pw, c=ut3.PackedVectors.pack(r, N=v.frame.N))
""")

# TestUT3CorewiseTranspose
t = sub(t, """                c = np.random.randn(*((2,) + C))                       # residual W+C
                self._cmp(*xu.apply_corewise_transpose(ww, c=c),
""", """                c = np.random.randn(*((2,) + C))                       # residual W+C
                self._cmp(*xu.apply_corewise_transpose(ut3.PackedVectors.pack(ww, N=xu.N), c=c),
""")
t = sub(t, """                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                self._cmp(*xu.probe_corewise_transpose(ww, c=zt),
""", """                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                self._cmp(*xu.probe_corewise_transpose(ut3.PackedVectors.pack(ww, N=xu.N),
                                                       c=ut3.PackedVectors.pack(zt, N=xu.N)),
""")

# TestUT3ProbingHardening
t = sub(t, """                v = _uniform_tangent(C, K, force_pad=fp)
                d = _corrupt_tangent(v)
                self.assertTrue(self._equal_supercores(v.probe(ww), d.probe(ww)))
                self.assertTrue(np.allclose(np.asarray(v.apply(ww)), np.asarray(d.apply(ww)), atol=1e-9))
""", """                v = _uniform_tangent(C, K, force_pad=fp)
                d = _corrupt_tangent(v)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self.assertTrue(self._equal_supercores(v.probe(pw).unpack(), d.probe(pw).unpack()))
                self.assertTrue(np.allclose(np.asarray(v.apply(pw)), np.asarray(d.apply(pw)), atol=1e-9))
""")
t = sub(t, """                bd = _corrupt(v.frame)                                    # corrupt the frame padding only
                r = [np.random.randn(*z.shape) for z in v.probe(ww)]
                c = np.random.randn(*np.asarray(v.apply(ww)).shape)
                pairs = [(ut3m.UT3Tangent.probe_transpose, (ww, r)),
                         (ut3m.UT3Tangent.apply_transpose, (ww, c)),
""", """                bd = _corrupt(v.frame)                                    # corrupt the frame padding only
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
                c = np.random.randn(*np.asarray(v.apply(pw)).shape)
                pairs = [(ut3m.UT3Tangent.probe_transpose, (pw, ut3.PackedVectors.pack(r, N=v.frame.N))),
                         (ut3m.UT3Tangent.apply_transpose, (pw, c)),
""")
t = sub(t, """                v = _uniform_tangent(C, K, force_pad=fp)
                r = [np.random.randn(*z.shape) for z in v.probe(ww)]
                c = np.random.randn(*np.asarray(v.apply(ww)).shape)
                for sop in (True, False):
                    K_new = tuple(K) if sop else (2,) + tuple(K)         # sum: K ; keep: W + K (W = (2,))
                    exp = _expected_gauge_masks(v.frame, K_new)
                    outs = [ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r, sum_over_samples=sop),
                            ut3m.UT3Tangent.apply_transpose(v.frame, ww, c=c, sum_over_samples=sop),
""", """                v = _uniform_tangent(C, K, force_pad=fp)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
                c = np.random.randn(*np.asarray(v.apply(pw)).shape)
                pr = ut3.PackedVectors.pack(r, N=v.frame.N)
                for sop in (True, False):
                    K_new = tuple(K) if sop else (2,) + tuple(K)         # sum: K ; keep: W + K (W = (2,))
                    exp = _expected_gauge_masks(v.frame, K_new)
                    outs = [ut3m.UT3Tangent.probe_transpose(v.frame, pw, c=pr, sum_over_samples=sop),
                            ut3m.UT3Tangent.apply_transpose(v.frame, pw, c=c, sum_over_samples=sop),
""")
t = sub(t, """                xd = _corrupt(xu)
                c = np.random.randn(*((2,) + C))
                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                self.assertTrue(self._equal_supercores(xu.apply_corewise_transpose(ww, c=c),
                                                       xd.apply_corewise_transpose(ww, c=c)))
                self.assertTrue(self._equal_supercores(xu.entries_corewise_transpose(index, c=c),
                                                       xd.entries_corewise_transpose(index, c=c)))
                self.assertTrue(self._equal_supercores(xu.probe_corewise_transpose(ww, c=zt),
                                                       xd.probe_corewise_transpose(ww, c=zt)))
""", """                xd = _corrupt(xu)
                c = np.random.randn(*((2,) + C))
                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                pw, pz = ut3.PackedVectors.pack(ww, N=xu.N), ut3.PackedVectors.pack(zt, N=xu.N)
                self.assertTrue(self._equal_supercores(xu.apply_corewise_transpose(pw, c=c),
                                                       xd.apply_corewise_transpose(pw, c=c)))
                self.assertTrue(self._equal_supercores(xu.entries_corewise_transpose(index, c=c),
                                                       xd.entries_corewise_transpose(index, c=c)))
                self.assertTrue(self._equal_supercores(xu.probe_corewise_transpose(pw, c=pz),
                                                       xd.probe_corewise_transpose(pw, c=pz)))
""")
F[P] = t
F.write()
