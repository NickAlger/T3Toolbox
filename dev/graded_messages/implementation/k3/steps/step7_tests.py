"""K3 part A, step 7's test conversions: the nodes the first full run of part A on the working tree showed red, each
with its cause read from that run (`scratchpad/k3_partA_close/suite1_v.log`: an array index reaching the frontend's
``check_index`` (C3) or the engine (E1) on a ragged point; a ragged face given a uniform point (L1); a probe full
weight given as one array to the batch's ``check`` (C2)). Part T's standard: the same samples, W, cases and subTest
labels; a change of expectation only where prose §0 names the row. Tags as part T's: MADE (the index made as a tuple
where it is made), CALL (``tuple(index)`` at the ragged call), IDIOM, EXPECT, TWIN (a ragged face's call on a uniform
point moved to its uniform twin, L1).

    python3 step7_tests.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ----------------------------------------------------------------------------------------------- tests/test_fitting.py
P = 'tests/test_fitting.py'
t = F[P]
# IDIOM: the dense entries helper reads numpy's multi-index, d arrays of one shape W (it indexed with the rows of the
# (d,)+W array, the same entries)
t = sub(t, """def entries_dense(T, index, n_c):
    '''Entries of a dense tensor at integer ``index`` (shape ``(d,)+W``): ``T[index]``, returned ``W + C``.'''
    d = index.shape[0]
    n_w = index.ndim - 1
    sel = (slice(None),) * n_c + tuple(index[i] for i in range(d))
""", """def entries_dense(T, index, n_c):
    '''Entries of a dense tensor at integer ``index`` (``d`` arrays of one shape ``W``): ``T[index]``, returned
    ``W + C``.'''
    n_w = np.ndim(index[0])
    sel = (slice(None),) * n_c + tuple(index)
""")
# MADE: TestLocalModel's fixture (ragged points only): its index feeds the batch, the frontend transposes and the
# dense helper above
t = sub(t, "        sample = np.stack([np.random.randint(0, N, size=m) for N in SHAPE])   # (d,)+W\n",
        "        sample = tuple(np.random.randint(0, N, size=m) for N in SHAPE)          # d members, W = (m,)\n")
# CALL: the ragged twin of TestUniformLayerLocalModel's uniform pair (which keeps its packed (d,)+W index)
t = sub(t, "                    rmodel = _model(rgeom, x.to_t3(), kind, sample, data, o, w)        # the ragged twin\n",
        "                    rsample = tuple(sample) if kind == 'entries' else sample           # ragged: d members\n"
        "                    rmodel = _model(rgeom, x.to_t3(), kind, rsample, data, o, w)       # the ragged twin\n")
# CALL: the ragged setups of the plain exact models (the uniform ones keep the packed (d,)+W index)
t = sub(t, """                        m, blm = _pair(geom, xx, kind, sample, data, None, w, hessian='exact')
""", """                        s = tuple(sample) if kind == 'entries' and xx is x else sample   # ragged: d members
                        m, blm = _pair(geom, xx, kind, s, data, None, w, hessian='exact')
""")
# CALL: every kind builds exact (one ragged and two uniform geometries share the build; pack_batch packs the tuple)
t = sub(t, "        builds = {'apply': (ww, x.apply(ww), None), 'entries': (idx, x.entries(tuple(idx)), None),\n",
        "        builds = {'apply': (ww, x.apply(ww), None), 'entries': (tuple(idx), x.entries(tuple(idx)), None),\n")
F[P] = t

# -------------------------------------------------------------------------------------- tests/backend/test_curvature.py
P = 'tests/backend/test_curvature.py'
t = F[P]
# CALL: one fit on both layers (F.uniform packs the tuple with pack_batch)
t = sub(t, "                'entries': F.fit(_MANIFOLD, 'entries', index, other.entries(tuple(index)))}\n",
        "                'entries': F.fit(_MANIFOLD, 'entries', tuple(index), other.entries(tuple(index)))}\n")
# TWIN (L1): a ragged face given uniform supercores refuses them, naming its twin; the test's claim (the uniform
# call gives the ragged real block) is made of the twin, with the same arguments
t = sub(t, '''    def test_uniform_supercores(self):
        """The kernels are polymorphic: packed uniform supercores (clean padding) give the ragged real block."""
        import t3toolbox.backend.ut3_conversions as u3c
        import t3toolbox.backend.ut3_operations as u3o
        rng = np.random.default_rng(57)
        for kind in _PLAIN_KINDS:
            hess = _plain_ops(kind)[0]
''', '''    def test_uniform_supercores(self):
        """The uniform twins (``ut3_sampling``; the ragged functions refuse a uniform point and name them) on packed
        uniform supercores (clean padding) give the ragged real block."""
        import t3toolbox.backend.ut3_conversions as u3c
        import t3toolbox.backend.ut3_operations as u3o
        import t3toolbox.backend.ut3_sampling as ut3_sampling
        rng = np.random.default_rng(57)
        for kind in _PLAIN_KINDS:
            hess = _plain_ops(kind)[0]
            twin = getattr(ut3_sampling, 'ut3_%s_corewise_hessian' % kind)
            uhess = lambda z, s, th, dd: twin(th, s, z, dd)                     # the argument order of _plain_ops
''')
t = sub(t, "                        oB, oG = hess(z_u, s_u, th_u, dir_u)\n",
        "                        oB, oG = uhess(z_u, s_u, th_u, dir_u)\n")
F[P] = t

# -------------------------------------------------------------------------------------- tests/backend/test_optimizers.py
P = 'tests/backend/test_optimizers.py'
# CALL: one fit on both layers (F.uniform packs the tuple with pack_batch)
F[P] = sub(F[P], "'apply': (ww, dense_apply(Ad, ww)), 'entries': (index, Ad[tuple(index)])}",
           "'apply': (ww, dense_apply(Ad, ww)),\n                'entries': (tuple(index), Ad[tuple(index)])}")

# ------------------------------------------------------------------------------------- tests/test_optimizers_frontend.py
P = 'tests/test_optimizers_frontend.py'
# MADE: one batch for the ragged and the uniform run (prepare_batch packs the tuple for the uniform point)
F[P] = sub(F[P], """        sample = np.stack([rng.integers(0, N, size=3 * W) for N in shape])
        clean = np.asarray(target.entries(tuple(sample)))
""", """        sample = tuple(rng.integers(0, N, size=3 * W) for N in shape)
        clean = np.asarray(target.entries(sample))
""")

# ------------------------------------------------------------------------------------ tests/oracle_sweeps/sweep_models.py
P = 'tests/oracle_sweeps/sweep_models.py'
# MADE: the sweeps' index (the O2 model, O2 optimizer and exact-Hessian sweeps; ragged and uniform, pack_batch packing
# the tuple); the dense oracle reads it with np.asarray, the same (d,)+W array
F[P] = sub(F[P], """    index = np.stack([rng.integers(0, N, size=W) for N in shape])
    if kind == 'apply':
        return ww
    if kind == 'probe':
        return ww
    if kind == 'entries':
        return index
    if kind in ('apply_derivatives', 'probe_derivatives'):
        return (ww, pp)
    return (tuple(index), pp)
""", """    index = tuple(rng.integers(0, N, size=W) for N in shape)
    if kind == 'apply':
        return ww
    if kind == 'probe':
        return ww
    if kind == 'entries':
        return index
    if kind in ('apply_derivatives', 'probe_derivatives'):
        return (ww, pp)
    return (index, pp)
""")

# ---------------------------------------------------------------------------------------------- tests/test_dispatch.py
P = 'tests/test_dispatch.py'
# EXPECT (row C2, two rows): a probe full weight given as one array is refused by its container (TypeError); the
# row's subject, a full weight of another shape, kept for the probe kind on the ragged form (d arrays of shape (3,))
F[P] = sub(F[P], """                with self.assertRaisesRegex(ValueError, 'the full weight of the %s kind' % kind):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, jnp.ones((3,)), b))(
                        sample, y, weight, b)
""", """                bad_full = [jnp.ones((3,))] * 3 if kind == 'probe' else jnp.ones((3,))    # probe: d arrays
                with self.assertRaisesRegex(ValueError, 'the full weight of the %s kind' % kind):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, bad_full, b))(
                        sample, y, weight, b)
                if kind == 'probe':                         # one array: the container's TypeError (C2)
                    with self.assertRaisesRegex(TypeError, 'the full weight of the probe kind is a tuple or a list'):
                        jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, jnp.ones((3,)), b))(
                            sample, y, weight, b)
""")

F.write()
