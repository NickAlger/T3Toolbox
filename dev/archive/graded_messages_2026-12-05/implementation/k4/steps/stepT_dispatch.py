"""K4 part T: ``tests/test_dispatch.py`` (15 nodes of the red list: 10 CALL-B, 5 CALL-U).

- CALL-B (10), by flow: ``_fmodel`` hands ``F.old_vocabulary``'s batch (a backend batch) to ``fitting.local_model``:
  it now hands ``F.frontend_batch(batch, x)`` (``stepT_fits.py``; packed to ``x.N`` for a uniform point, as the
  frontend packed the backend batch before), which covers ``test_jit_fitting``, ``test_jit_optimizer_wholestep``,
  ``test_jit_shared_geometry_fitting``, ``test_jit_exact_frontend_local_model``, ``test_jit_shared_exact_local_model``,
  ``test_jit_uniform_local_model``, ``test_jit_shared_uniform_local_model``, ``test_jit_uniform_weighted_gn_model``,
  ``test_a_derived_kind_does_not_inherit_its_parents_cache_key``; ``test_jit_ragged_local_model_parameterized_kind``'s
  ``build_on_W`` hands ``local_model`` a ``dc.replace`` of that batch: ``F.frontend_batch`` of it.
- CALL-U (5): the uniform methods under ``jax.jit`` get their per-mode arguments as ``PackedVectors`` passed into
  the jitted function (a registered pytree: its array traced, its mode sizes static), made from the same jax arrays
  (``PackedVectors.pack(..., N=<the object's N>)``) in place of the members passed one by one: ``test_jit_uniform``
  (apply, probe), ``test_jit_uniform_probing`` (probe, apply, the probe and apply transposes),
  ``test_jit_uniform_corewise_transpose`` (apply, probe; the probe's sample and residual are the same ``ww``, as
  before), ``test_jit_ut3_unscale_coordinates`` (the method's scales; the backend function and the ragged method keep
  the ragged scales). ``test_jit_uniform_derivatives`` goes through ``tests/_derivative_data.py``, which packs inside
  the jitted function (``stepT_derivative_data.py``). The entries index is one array already.

    python3 -B stepT_dispatch.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_dispatch.py'
t = F[P]

# ---- CALL-B
t = sub(t, """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, oracle, batch, x, **kw)
""", """    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, oracle, F.frontend_batch(batch, x), x, **kw)
""")
t = sub(t, """            return fitting.local_model(t3m.MANIFOLD, oracle, dc.replace(batch, block_weight=None, full_weight=full), x)
""", """            return fitting.local_model(t3m.MANIFOLD, oracle,
                                       F.frontend_batch(dc.replace(batch, block_weight=None, full_weight=full), x), x)
""")

# ---- CALL-U
t = sub(t, """        unscaled = jax.jit(lambda ux, scales: ux.unscale_coordinates(scales))(self.ux, jscales)
""", """        unscaled = jax.jit(lambda ux, scales: ux.unscale_coordinates(scales))(
            self.ux, ut3.PackedVectors.pack(jscales, N=self.ux.N))                 # the method's form (K4)
""")
t = sub(t, """        self.assert_jit_uniform(lambda u, *v: u.apply(v), ux, *self.uvecs)
        self.assert_jit_uniform(lambda u, i: u.entries(i), ux, self.uidx)
        self.assert_jit_uniform(lambda u, *w: u.probe(w), ux, *self.uww)
""", """        self.assert_jit_uniform(lambda u, v: u.apply(v), ux, ut3.PackedVectors.pack(self.uvecs, N=ux.N))
        self.assert_jit_uniform(lambda u, i: u.entries(i), ux, self.uidx)
        self.assert_jit_uniform(lambda u, w: u.probe(w), ux, ut3.PackedVectors.pack(self.uww, N=ux.N))
""")
t = sub(t, """        idx = jnp.array([[1, 2], [2, 3], [3, 0]])                           # (d,) + W
        self.assert_jit_jax(lambda t, *w: t.probe(w), v, *ww)
        self.assert_jit_jax(lambda t, *w: t.apply(w), v, *ww)
        self.assert_jit_jax(lambda t, i: t.entries(i), v, idx)
""", """        idx = jnp.array([[1, 2], [2, 3], [3, 0]])                           # (d,) + W
        pw = ut3.PackedVectors.pack(ww, N=v.frame.N)                        # the uniform methods' form (K4)
        self.assert_jit_jax(lambda t, w: t.probe(w), v, pw)
        self.assert_jit_jax(lambda t, w: t.apply(w), v, pw)
        self.assert_jit_jax(lambda t, i: t.entries(i), v, idx)
""")
t = sub(t, """        self.assert_jit_jax(
            lambda r0, r1, r2, *w: ut3m.UT3Tangent.probe_transpose(bj, w, c=(r0, r1, r2)).to_dense(),
            *rr, *ww)
        self.assert_jit_jax(
            lambda c, *w: ut3m.UT3Tangent.apply_transpose(bj, w, c=c).to_dense(), cc, *ww)
""", """        self.assert_jit_jax(
            lambda r, w: ut3m.UT3Tangent.probe_transpose(bj, w, c=r).to_dense(),
            ut3.PackedVectors.pack(rr, N=bj.N), pw)
        self.assert_jit_jax(
            lambda c, w: ut3m.UT3Tangent.apply_transpose(bj, w, c=c).to_dense(), cc, pw)
""")
t = sub(t, """        cc = jnp.array(np.random.randn(2))
        self.assert_jit_jax(lambda u, c, *w: u.apply_corewise_transpose(w, c=c), xu, cc, *ww)
        self.assert_jit_jax(lambda u, c, i: u.entries_corewise_transpose(i, c=c), xu, cc, idx)
        self.assert_jit_jax(lambda u, *w: u.probe_corewise_transpose(w[3:], c=w[:3]),
                            xu, *ww, *ww)
""", """        cc = jnp.array(np.random.randn(2))
        pw = ut3.PackedVectors.pack(ww, N=xu.N)                             # the uniform methods' form (K4)
        self.assert_jit_jax(lambda u, c, w: u.apply_corewise_transpose(w, c=c), xu, cc, pw)
        self.assert_jit_jax(lambda u, c, i: u.entries_corewise_transpose(i, c=c), xu, cc, idx)
        self.assert_jit_jax(lambda u, w, c: u.probe_corewise_transpose(w, c=c),
                            xu, pw, pw)
""")
F[P] = t
F.write()
