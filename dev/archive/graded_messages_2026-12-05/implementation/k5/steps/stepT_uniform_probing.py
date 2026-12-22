"""K5 part T: ``tests/test_uniform_probing.py`` (2 nodes of the red list, ENG: ``TestTransposeOutputHygiene``'s
``test_tangent_transposes`` and ``test_corewise_transposes``, whose uniform faces get the ragged sample and the
ragged probe residual ``z`` that the ragged faces get too).

The wrappers take the uniform object's ``N`` (``uframe.N``, ``xu.N``) and make the packed sample and probe residual
once (``packing.pack_vectors``), for the uniform faces only (at the call: the same ``ww`` and ``z`` serve the ragged
faces, element by element, as before). The index is packed by the test already.

    python3 -B stepT_uniform_probing.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_uniform_probing.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.sampling_variables as sampling_variables
""", """import t3toolbox.backend.packing as packing
import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.sampling_variables as sampling_variables
""")
t = sub(t, """    def _tangent_wrappers(self, shape, C, K):
        \"\"\"(name, uniform face, ragged face, residual) -- each face a function of (frame data, sum_over_samples).\"\"\"
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(13)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        return [
            ('probe', lambda f, s: utvs.utv_probe_transpose(f, ww, z, sum_over_samples=s),
             lambda f, r, s: bprobing.tv_probe_transpose(f, ww, r, sum_over_samples=s), z),
            ('apply', lambda f, s: utvs.utv_apply_transpose(f, ww, c, sum_over_samples=s),
""", """    def _tangent_wrappers(self, shape, N, C, K):
        \"\"\"(name, uniform face, ragged face, residual) -- each face a function of (frame data, sum_over_samples); the
        uniform faces take the sample and the probe residual packed to the frame's ``N``.\"\"\"
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(13)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        ww_u, z_u = packing.pack_vectors(ww, N=N), packing.pack_vectors(z, N=N)
        return [
            ('probe', lambda f, s: utvs.utv_probe_transpose(f, ww_u, z_u, sum_over_samples=s),
             lambda f, r, s: bprobing.tv_probe_transpose(f, ww, r, sum_over_samples=s), z),
            ('apply', lambda f, s: utvs.utv_apply_transpose(f, ww_u, c, sum_over_samples=s),
""")
t = sub(t, """                for name, op, ragged, res in self._tangent_wrappers(uframe.shape, C, K):
""", """                for name, op, ragged, res in self._tangent_wrappers(uframe.shape, uframe.N, C, K):
""")
t = sub(t, """    def _corewise_wrappers(self, shape, C, K):
        \"\"\"(name, uniform face, ragged face, residual) -- each face a function of (point data, sum_over_samples).\"\"\"
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(14)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        return [
            ('probe', lambda d, s: ut3s.ut3_probe_corewise_transpose(d, ww, z, sum_over_samples=s),
             lambda x, r, s: bprobing.t3_probe_corewise_transpose(x, ww, r, sum_over_samples=s), z),
            ('apply', lambda d, s: ut3s.ut3_apply_corewise_transpose(d, ww, c, sum_over_samples=s),
""", """    def _corewise_wrappers(self, shape, N, C, K):
        \"\"\"(name, uniform face, ragged face, residual) -- each face a function of (point data, sum_over_samples); the
        uniform faces take the sample and the probe residual packed to the point's ``N``.\"\"\"
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(14)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        ww_u, z_u = packing.pack_vectors(ww, N=N), packing.pack_vectors(z, N=N)
        return [
            ('probe', lambda d, s: ut3s.ut3_probe_corewise_transpose(d, ww_u, z_u, sum_over_samples=s),
             lambda x, r, s: bprobing.t3_probe_corewise_transpose(x, ww, r, sum_over_samples=s), z),
            ('apply', lambda d, s: ut3s.ut3_apply_corewise_transpose(d, ww_u, c, sum_over_samples=s),
""")
t = sub(t, """                for name, op, ragged, res in self._corewise_wrappers(xu.shape, C, K):
""", """                for name, op, ragged, res in self._corewise_wrappers(xu.shape, xu.N, C, K):
""")
F[P] = t
F.write()
