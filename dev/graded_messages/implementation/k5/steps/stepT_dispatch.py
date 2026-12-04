"""K5 part T: ``tests/test_dispatch.py`` (5 nodes of the red list: ENG 4, SC 1). The packing is made outside every
trace (K4 part T's rule: a packed jax array is the jit's argument or a closed-over constant).

- ``TestDispatch.test_jit_ut3_unscale_coordinates`` (SC): the backend calls take the scales packed to the tensor's
  ``N`` (``pscales``, ``jpscales``: ``packing.pack_vectors``); the method's row (a ``PackedVectors``, K4's) and the
  ragged method's row are unchanged.
- ``TestDispatch.test_jit_the_sampling_functions`` (ENG): the six uniform rows take the sample, and a probe ``z`` or
  ``Jp``, packed to the uniform point's ``N`` (``su``, ``zu``, ``Jpu``); the ragged rows keep the ragged ones.
- ``TestDispatch.test_jit_plain_kind_two_holes`` (ENG): the uniform two-hole (jitted and eager) takes the sample and
  the probe ``z`` packed to ``ux.N``; the ragged rows and the local models are unchanged.
- ``TestJetDtypeUnderX64.test_float32_in_float32_out`` (ENG): the three uniform ops read ``uline`` and ``ucp``, the
  line and the probe ``c`` packed to ``ux.N`` before the cast (the cast makes them float32 as it does the rest).
- ``TestCurvatureJvpOracle.test_uniform_probe_two_hole_at_jets_is_the_jvp_of_its_transpose`` (ENG): the line and
  ``zt`` packed to ``ux.N`` for the uniform transpose and two-hole.

    python3 -B stepT_dispatch.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_dispatch.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.linalg as linalg
""", """import t3toolbox.backend.linalg as linalg
import t3toolbox.backend.packing as packing
""")
# test_jit_ut3_unscale_coordinates
t = sub(t, """        jscales = [jnp.asarray(s) for s in scales]
        on_numpy = prep.ut3_unscale_coordinates(ut3.UniformTuckerTensorTrain.from_t3(self.x_np).data, scales)
        self.assertTrue(common.is_numpy_ndarray(on_numpy[0]))
        fn = lambda supercores, scales: prep.ut3_unscale_coordinates(supercores + self.ux.data[2:], scales)[:2]
        self.assert_jit_jax(fn, self.ux.data[:2], jscales)
        out = jax.jit(fn)(self.ux.data[:2], jscales)
        self.assertLess(norm(np.asarray(out[0]) - on_numpy[0]), 1e-12 * norm(on_numpy[0]))
        mixed = jax.jit(lambda supercores: prep.ut3_unscale_coordinates(supercores + self.ux.data[2:], scales)[0])
        self.assertTrue(common.is_jax_ndarray(mixed(self.ux.data[:2])))             # numpy scales, jax supercores
        eager = prep.ut3_unscale_coordinates(self.ux.data, jscales)
""", """        jscales = [jnp.asarray(s) for s in scales]
        pscales, jpscales = (packing.pack_vectors(s, N=self.ux.N) for s in (scales, jscales))   # the backend's form
        on_numpy = prep.ut3_unscale_coordinates(ut3.UniformTuckerTensorTrain.from_t3(self.x_np).data, pscales)
        self.assertTrue(common.is_numpy_ndarray(on_numpy[0]))
        fn = lambda supercores, scales: prep.ut3_unscale_coordinates(supercores + self.ux.data[2:], scales)[:2]
        self.assert_jit_jax(fn, self.ux.data[:2], jpscales)
        out = jax.jit(fn)(self.ux.data[:2], jpscales)
        self.assertLess(norm(np.asarray(out[0]) - on_numpy[0]), 1e-12 * norm(on_numpy[0]))
        mixed = jax.jit(lambda supercores: prep.ut3_unscale_coordinates(supercores + self.ux.data[2:], pscales)[0])
        self.assertTrue(common.is_jax_ndarray(mixed(self.ux.data[:2])))             # numpy scales, jax supercores
        eager = prep.ut3_unscale_coordinates(self.ux.data, jpscales)
""")
# test_jit_the_sampling_functions
t = sub(t, """            z = getattr(module, 't3_%s' % kind)(x, tuple(s), **kw)
            Jp = getattr(module, 'tv_%s' % kind)(frame, var, tuple(s), **kw)
            calls = {
""", """            z = getattr(module, 't3_%s' % kind)(x, tuple(s), **kw)
            Jp = getattr(module, 'tv_%s' % kind)(frame, var, tuple(s), **kw)
            N = ux[0].shape[-1]                                             # the uniform calls: packed, to N
            su = s if kind == 'entries' else packing.pack_vectors(s, N=N, len_P=1)
            zu, Jpu = (packing.pack_vectors(z, N=N), packing.pack_vectors(Jp, N=N)) if kind == 'probe' else (z, Jp)
            calls = {
""")
t = sub(t, """                'ut3': (lambda a, b, s_: getattr(ut3s, 'ut3_%s' % kind)(upt(a, b), s_, **kw), ux[0], ux[1], s),
                'utv': (lambda a, b, c, d, va, vb, s_: getattr(utvs, 'utv_%s' % kind)(
                    ufr(a, b, c, d), (va, vb), s_, **kw), *uf[:4], *uv[:2], s),
                'utv_transpose': (lambda a, b, c, d, s_, r_: getattr(utvs, 'utv_%s_transpose' % kind)(
                    ufr(a, b, c, d), s_, r_, **kw)[:2], *uf[:4], s, Jp),
                'ut3_corewise_tangent': (lambda a, b, s_, da, db: getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(
                    upt(a, b), s_, (da, db), **kw), ux[0], ux[1], s, ux[0], ux[1]),
                'ut3_corewise_transpose': (lambda a, b, s_, r_: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(
                    upt(a, b), s_, r_, **kw), ux[0], ux[1], s, z),
                'ut3_corewise_hessian': (lambda a, b, s_, r_, da, db: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(
                    upt(a, b), s_, r_, (da, db), **kw), ux[0], ux[1], s, z, ux[0], ux[1]),
""", """                'ut3': (lambda a, b, s_: getattr(ut3s, 'ut3_%s' % kind)(upt(a, b), s_, **kw), ux[0], ux[1], su),
                'utv': (lambda a, b, c, d, va, vb, s_: getattr(utvs, 'utv_%s' % kind)(
                    ufr(a, b, c, d), (va, vb), s_, **kw), *uf[:4], *uv[:2], su),
                'utv_transpose': (lambda a, b, c, d, s_, r_: getattr(utvs, 'utv_%s_transpose' % kind)(
                    ufr(a, b, c, d), s_, r_, **kw)[:2], *uf[:4], su, Jpu),
                'ut3_corewise_tangent': (lambda a, b, s_, da, db: getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(
                    upt(a, b), s_, (da, db), **kw), ux[0], ux[1], su, ux[0], ux[1]),
                'ut3_corewise_transpose': (lambda a, b, s_, r_: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(
                    upt(a, b), s_, r_, **kw), ux[0], ux[1], su, zu),
                'ut3_corewise_hessian': (lambda a, b, s_, r_, da, db: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(
                    upt(a, b), s_, r_, (da, db), **kw), ux[0], ux[1], su, zu, ux[0], ux[1]),
""")
# test_jit_plain_kind_two_holes
t = sub(t, """        for name, (z, s, hess, uhess) in kinds.items():
            with self.subTest(kind=name):
                self.assert_jit_jax(lambda zz, th, dd: hess(th, tuple(s), zz, dd), z, theta, dirs)
                u = lambda a, b: (a, b, ux.data[2], ux.data[3])                  # masks: host constants, closed over
                jitted = jax.jit(lambda zz, a, b, da, db: uhess(u(a, b), s, zz, (da, db)))(z, *ux.data[:2], *u_dirs)
                self._leaves_all_jax(jitted)
                to_np = lambda t: jax.tree_util.tree_map(np.asarray, t)
                eager = uhess((np.asarray(ux.data[0]), np.asarray(ux.data[1]), ux.data[2], ux.data[3]),
                              to_np(s) if name != 'entries' else np.asarray(s), to_np(z), to_np(u_dirs))
""", """        for name, (z, s, hess, uhess) in kinds.items():
            with self.subTest(kind=name):
                self.assert_jit_jax(lambda zz, th, dd: hess(th, tuple(s), zz, dd), z, theta, dirs)
                su = s if name == 'entries' else packing.pack_vectors(s, N=ux.N)       # the uniform calls: packed
                zu = packing.pack_vectors(z, N=ux.N) if name == 'probe' else z
                u = lambda a, b: (a, b, ux.data[2], ux.data[3])                  # masks: host constants, closed over
                jitted = jax.jit(lambda zz, a, b, da, db: uhess(u(a, b), su, zz, (da, db)))(zu, *ux.data[:2], *u_dirs)
                self._leaves_all_jax(jitted)
                to_np = lambda t: jax.tree_util.tree_map(np.asarray, t)
                eager = uhess((np.asarray(ux.data[0]), np.asarray(ux.data[1]), ux.data[2], ux.data[3]),
                              np.asarray(su), to_np(zu), to_np(u_dirs))
""")
# test_float32_in_float32_out
t = sub(t, """            'ut3_probe_corewise_hessian': lambda X: ut3s.ut3_probe_corewise_hessian(X['ux'], X['line'], X['cp'],
                                                                                   X['udirs'], order),
            'utv_probe_transpose': lambda X: utvs.utv_probe_transpose(X['uframe'], X['line'], X['cp'], order)[:2],
            'utv_apply': lambda X: utvs.utv_apply(X['uframe'], X['uv'], X['line'], order),
        }
        base = dict(x=x.data, frame=tangent.frame.data, v=tangent.variations.data, line=line, cp=cp, ca=ca, ce=ce,
                    dirs=dirs, ux=ux.data, udirs=udirs, uframe=utangent.frame.data, uv=utangent.variations.data)
""", """            'ut3_probe_corewise_hessian': lambda X: ut3s.ut3_probe_corewise_hessian(X['ux'], X['uline'], X['ucp'],
                                                                                   X['udirs'], order),
            'utv_probe_transpose': lambda X: utvs.utv_probe_transpose(X['uframe'], X['uline'], X['ucp'], order)[:2],
            'utv_apply': lambda X: utvs.utv_apply(X['uframe'], X['uv'], X['uline'], order),
        }
        base = dict(x=x.data, frame=tangent.frame.data, v=tangent.variations.data, line=line, cp=cp, ca=ca, ce=ce,
                    dirs=dirs, ux=ux.data, udirs=udirs, uframe=utangent.frame.data, uv=utangent.variations.data,
                    uline=packing.pack_vectors(line, N=ux.N, len_P=1), ucp=packing.pack_vectors(cp, N=ux.N))
""")
# test_uniform_probe_two_hole_at_jets_is_the_jvp_of_its_transpose
t = sub(t, """        line = affine_jet(ww, pp)                                                      # the jet shape (order,)
        transpose = lambda th: ut3s.ut3_probe_corewise_transpose(
            (th[0], th[1], shape, masks), line, zt, order=(order,))
        hessian = lambda th, dd: tuple(jnp.moveaxis(a, 1, 0) for a in ut3s.ut3_probe_corewise_hessian(
            (th[0], th[1], shape, masks), line, zt, dd, order=(order,)))               # (d, K, ...) -> (K, d, ...)
""", """        line = affine_jet(ww, pp)                                                      # the jet shape (order,)
        line, zt = packing.pack_vectors(line, N=ux.N, len_P=1), packing.pack_vectors(zt, N=ux.N)   # packed (K5)
        transpose = lambda th: ut3s.ut3_probe_corewise_transpose(
            (th[0], th[1], shape, masks), line, zt, order=(order,))
        hessian = lambda th, dd: tuple(jnp.moveaxis(a, 1, 0) for a in ut3s.ut3_probe_corewise_hessian(
            (th[0], th[1], shape, masks), line, zt, dd, order=(order,)))               # (d, K, ...) -> (K, d, ...)
""")
F[P] = t
F.write()
