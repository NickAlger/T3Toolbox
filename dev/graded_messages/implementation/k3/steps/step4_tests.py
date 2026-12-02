"""K3 part A, step 4's test conversions: what step 4's refusers make possible or change (plan §1 step 4, §3), held to
part T's standard (the same samples, W, cases and subTest labels; a change of expectation only where prose §0 names the
row). Tags as part T's: MADE, CALL, IDIOM, EXPECT (a row whose exception changes: a change of behaviour, recorded in the
handover, not a weakening).

    python3 step4_tests.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# IDIOM: the derivative harness one-hots the index through index_to_one_hot, a ragged-layer function, for the ragged
# and the uniform classes alike (the uniform callers keep their (d,)+W array): its members, as a tuple (A1)
P = 'tests/_derivative_data.py'
F[P] = sub(F[P], "        return 'apply', jets.affine_jet(jets.index_to_one_hot(sample, shape), pp)",
           "        return 'apply', jets.affine_jet(jets.index_to_one_hot(tuple(sample), shape), pp)")

# EXPECT (a test of the array form, two rows): on a ragged frame one array is refused (E1) before its count is read;
# the same index as its members has its count refused (E3: a leading 4 is no longer cut silently)
P = 'tests/test_sampling_uniform.py'
F[P] = sub(F[P], """            for layout, frame in (('ragged', case.ragged_frame(())), ('uniform', case.frame)):
                with self.subTest(rows=rows, layout=layout):
                    with self.assertRaisesRegex(ValueError, r'one row per mode, shape \\(d,\\) \\+ W with d = 3'):
                        sv.sampling_variables('entries', frame, index, ('z',))
""", """            for layout, frame in (('ragged', case.ragged_frame(())), ('uniform', case.frame)):
                with self.subTest(rows=rows, layout=layout):
                    if layout == 'ragged':                  # one array is refused; its members, by their count
                        with self.assertRaisesRegex(TypeError, r'on a ragged frame the entries index is a tuple or a '
                                                               r'list of 3 integer arrays'):
                            sv.sampling_variables('entries', frame, index, ('z',))
                        with self.assertRaisesRegex(ValueError, r'the entries index has one member per mode, d = 3; '
                                                                r'got %d' % rows):
                            sv.sampling_variables('entries', frame, tuple(index), ('z',))
                    else:
                        with self.assertRaisesRegex(ValueError, r'one row per mode, shape \\(d,\\) \\+ W with d = 3'):
                            sv.sampling_variables('entries', frame, index, ('z',))
""")
# EXPECT (C3; plan §1a, measured: 12 subtests): the ragged methods refuse one array before its count or dtype is read;
# the same rows given as members keep their ValueError (the uniform methods take the array until K4, unchanged)
P = 'tests/test_frontend_sampling.py'
F[P] = sub(F[P], """        for label, s in {'d - 1 rows': idx[:2], 'a float index': idx.astype(float)}.items():
            for name, call in self.methods('entries').items():
                with self.subTest(case=label, method=name):
                    with self.assertRaises(ValueError):
                        call(s)
""", """        for label, s in {'d - 1 rows': idx[:2], 'a float index': idx.astype(float)}.items():
            for name, call in self.methods('entries').items():
                with self.subTest(case=label, method=name):
                    if name.startswith(('TT.', 'T3Tangent.')):      # ragged: one array refused, then the row's rule
                        with self.assertRaises(TypeError):
                            call(s)
                        with self.assertRaises(ValueError):
                            call(tuple(s))
                    else:
                        with self.assertRaises(ValueError):
                            call(s)
""")

# EXPECT (P1, decision 102; measured: the five subtests): the dense reference refuses a probe object given as one array
# (A7) and an apply or entries one given as a tuple (A8) with a TypeError; the two 'a mode axis of 1' rows are container
# rows now (one array), the count rule staying covered by 'd - 1 arrays'. No row dropped.
P = 'tests/test_sampling_definitions.py'
F[P] = sub(F[P], """            for label, weight in bad_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    with self.assertRaises(ValueError):
                        sdef.f(kind, P.frame, sample, order=case.order, y=y, full_weight=weight)
""", """            container = ('one per mode, (d,) + (1,) + (1,) + (1,)', 'a mode axis of 1', 'a tuple')   # the wrong form
            for label, weight in bad_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    with self.assertRaises(TypeError if label in container else ValueError):
                        sdef.f(kind, P.frame, sample, order=case.order, y=y, full_weight=weight)
""")
F[P] = sub(F[P], """                with self.subTest(kind=kind, y='a mode axis of 1'):
                    with self.assertRaises(ValueError):
                        sdef.r(kind, P.frame, sample, order=case.order, y=np.asarray(y[0])[None])
""", """                with self.subTest(kind=kind, y='a mode axis of 1'):
                    with self.assertRaises(TypeError):                  # one array: the wrong container
                        sdef.r(kind, P.frame, sample, order=case.order, y=np.asarray(y[0])[None])
""")
# EXPECT (§3: the rows split by exception): an apply or entries y or full weight given as a tuple (E4b, was a
# ValueError) and a probe one given as one array on a ragged frame (E4) are wrong containers, a TypeError
P = 'tests/test_engine_data_space.py'
WRONG = "            wrong_container = ('a tuple', 'a packed mode axis of 1')        # E4b, E4: a TypeError\n"
F[P] = sub(F[P], """            for label, value in bad_y.items():
                with self.subTest(kind=kind, y=label):
                    with self.assertRaises(ValueError):
                        self.call(kind, sample, order=o, y=value)
""", WRONG + """            for label, value in bad_y.items():
                with self.subTest(kind=kind, y=label):
                    with self.assertRaises(TypeError if label in wrong_container else ValueError):
                        self.call(kind, sample, order=o, y=value)
""")
F[P] = sub(F[P], """            for label, value in bad_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    with self.assertRaises(ValueError):
                        self.call(kind, sample, order=o, y=y, full_weight=value)
""", """            for label, value in bad_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    with self.assertRaises(TypeError if label in wrong_container else ValueError):
                        self.call(kind, sample, order=o, y=y, full_weight=value)
""")

# EXPECT (§3, K1): the oracle's own sums on a ragged frame refuse a mode-leading (here padded) probe y, read mode by
# mode before K3, as the engine does (E4)
P = 'tests/test_oracle_data_space.py'
F[P] = sub(F[P], """            ('ragged', 'a padded y on a ragged frame', x.data, dc.replace(good, y=packed.y),
             r'the data y of the probe kind \(mode 0\) has shape'),
""", """            ('ragged', 'a padded y on a ragged frame', x.data, dc.replace(good, y=packed.y),
             r'the data y of the probe kind is a tuple or a list of d arrays'),           # one array: a TypeError
""")
F[P] = sub(F[P], """                    with self.assertRaisesRegex(ValueError, words if want == ('y_block_sumsq',) else ''):
                        oracle.query(frame, batch, want)
""", """                    wrong_container = label == 'a padded y on a ragged frame'
                    with self.assertRaisesRegex(TypeError if wrong_container else ValueError,
                                                words if want == ('y_block_sumsq',) else ''):
                        oracle.query(frame, batch, want)
""")

# EXPECT (E5, decision 107): a held bond variable given as one array on a ragged frame is the wrong container, a
# TypeError stating its count (d + 1 = 4 bonds; "one per mode" and unpack_vectors are not its words). The row keeps its
# label and leaves the ValueError table for a subTest of its own.
P = 'tests/test_sampling_graph.py'
F[P] = sub(F[P], """            'one array, not a tuple': (sv.HeldVariables(mu=mu[0]), r"the held mu must be a tuple of 4; got ndarray"),
""", "")
F[P] = sub(F[P], """                with self.assertRaisesRegex(ValueError, pattern):
                    sv.sampling_variables('probe', self.frame, self.ww, ('w',), held=held)     # checked though unread
""", """                with self.assertRaisesRegex(ValueError, pattern):
                    sv.sampling_variables('probe', self.frame, self.ww, ('w',), held=held)     # checked though unread
        with self.subTest(case='one array, not a tuple'):           # the wrong container: a TypeError, its count
            with self.assertRaisesRegex(TypeError, r'on a ragged frame the held mu is a tuple or a list of 4 arrays, '
                                                   r'one per bond \\(the two ends included\\); got one array'):
                sv.sampling_variables('probe', self.frame, self.ww, ('w',), held=sv.HeldVariables(mu=mu[0]))
""")
# test_dispatch.py, the jit nodes part T reverted (class G): the index traced as d members (the reader reads a traced
# member with jnp), possible from this step; the uniform calls keep their array
P = 'tests/test_dispatch.py'
F[P] = sub(F[P], """        idx = jnp.array([1, 2, 3])
        self.assert_jit_jax(lambda a: a.to_dense(), self.x)
""", """        idx = tuple(jnp.array([1, 2, 3]))
        self.assert_jit_jax(lambda a: a.to_dense(), self.x)
""")                                                                                                     # MADE
F[P] = sub(F[P], """jnp.array([[1, 2], [2, 3], [3, 0]]))  # (d,) + W, W=(2,)""",
           """tuple(jnp.array([[1, 2], [2, 3], [3, 0]])))  # d members, W=(2,)""", count=2)            # MADE
F[P] = sub(F[P], """        self.assert_jit_jax(lambda a, i: a.entries(i), self.v_vstack, jnp.array([1, 2, 3]))  # tangent entries
""", """        self.assert_jit_jax(lambda a, i: a.entries(i), self.v_vstack, tuple(jnp.array([1, 2, 3])))  # tangent entries
""")                                                                                                     # MADE
F[P] = sub(F[P], """            jnp.ones(()), jnp.array([1, 2, 3]))
""", """            jnp.ones(()), tuple(jnp.array([1, 2, 3])))
""")                                                                                                     # MADE
# test_jit_the_sampling_functions: the ragged rows take tuple(s) (a tuple of jets for probe and apply, the members for
# entries); the uniform rows keep s                                                                    # CALL
for old, new in (("x_, s_, **kw), x, s),", "x_, s_, **kw), x, tuple(s)),"),
                 ("(f_, v_, s_, **kw), frame, var, s),", "(f_, v_, s_, **kw), frame, var, tuple(s)),"),
                 ("                                 frame, s, Jp),", "                                 frame, tuple(s), Jp),"),
                 ("x_, s_, d_, **kw), x, s, dirs),", "x_, s_, d_, **kw), x, tuple(s), dirs),"),
                 ("x_, s_, c_, **kw), x, s, z),", "x_, s_, c_, **kw), x, tuple(s), z),"),
                 ("sum_over_samples=False, **kw), x, s, z, dirs),", "sum_over_samples=False, **kw), x, tuple(s), z, dirs),")):
    F[P] = sub(F[P], old, new)
# test_jit_sampling_variables_the_entries_kind: the index made as its members (to_jax maps each)        # MADE
F[P] = sub(F[P], "        index = np.array([[0, 3, 3, 1], [4, 4, 0, 2], [2, 0, 2, 2]])\n",
           "        index = tuple(np.array([[0, 3, 3, 1], [4, 4, 0, 2], [2, 0, 2, 2]]))\n")
# test_jit_input_jet_helpers: index_to_one_hot of the traced members                                     # CALL
F[P] = sub(F[P], """        self.assert_jit_jax(one_hot, jnp.asarray(index))
        self.assert_eager_jax(one_hot, jnp.asarray(index))
        for a, b in zip(jax.jit(one_hot)(jnp.asarray(index)), on_numpy):
""", """        self.assert_jit_jax(one_hot, tuple(jnp.asarray(index)))
        self.assert_eager_jax(one_hot, tuple(jnp.asarray(index)))
        for a, b in zip(jax.jit(one_hot)(tuple(jnp.asarray(index))), on_numpy):
""")
# test_jit_plain_kind_two_holes: the ragged calls and the ragged fit take tuple(s); the uniform ones keep s  # CALL
for old, new in (("self.assert_jit_jax(lambda zz, th, dd: hess(th, s, zz, dd), z, theta, dirs)",
                  "self.assert_jit_jax(lambda zz, th, dd: hess(th, tuple(s), zz, dd), z, theta, dirs)"),
                 ("data = forward(t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data, s)",
                  "data = forward(t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data, tuple(s))"),
                 ("fit = F.fit(bgeo.ManifoldGeometryOps(), name, s, data,",
                  "fit = F.fit(bgeo.ManifoldGeometryOps(), name, tuple(s), data,")):
    F[P] = sub(F[P], old, new)
# test_jit_fitting: the entries model's index made as its members                                        # MADE
F[P] = sub(F[P], "        index = jnp.array([[1, 2], [2, 3], [3, 0]])              # (d,)+W, W=(2,)\n",
           "        index = tuple(jnp.array([[1, 2], [2, 3], [3, 0]]))       # d members, W=(2,)\n")
# test_the_checkers_run_under_jit: the batch's index as its members (MADE); d - 1 of them meet check_index's count,
# whose words are packing's (EXPECT: the alternative of the old checker's words replaced by packing's)
F[P] = sub(F[P], "        index = jnp.asarray(np.stack([rng.integers(0, n, size=W) for n in shape]))\n        y_probe",
           "        index = tuple(jnp.asarray(np.stack([rng.integers(0, n, size=W) for n in shape])))\n        y_probe")
F[P] = sub(F[P], "with self.assertRaisesRegex(ValueError, 'one array per mode|index must have shape'):",
           "with self.assertRaisesRegex(ValueError, 'one array per mode|one integer array per mode'):")
# test_fitting.py::TestFactoryValidation::test_mismatches_are_named_value_errors (class D): the index-rows row keeps its
# subject (d - 1 members: the count, a ValueError) given as members; the data from the full index's members   # CALL
P = 'tests/test_fitting.py'
F[P] = sub(F[P], "            model('entries', idx[:2], x.entries(idx))                                  # index rows\n",
           "            model('entries', tuple(idx[:2]), x.entries(tuple(idx)))                    # index rows\n")
# test_block_sums.py (class B: the batch, its oracle on a ragged frame and the engine): the index made as its members
# where it is made (the same draws)                                                                      # MADE
P = 'tests/test_block_sums.py'
F[P] = sub(F[P], '''    """Input jets of 2 slots on every jet axis, or an index (d,)+W."""
    if kind == 'entries':
        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])
''', '''    """Input jets of 2 slots on every jet axis, or an index: d integer arrays of shape W."""
    if kind == 'entries':
        return tuple(rng.integers(0, N, size=W) for N in SHAPE)
''')
# test_sampling_typed.py::TestTheOracle (class B): the batch's index made as its members                 # MADE
P = 'tests/test_sampling_typed.py'
F[P] = sub(F[P], "            return np.stack([self.rng.integers(0, n, size=(6,)) for n in SHAPE])\n",
           "            return tuple(self.rng.integers(0, n, size=(6,)) for n in SHAPE)\n")
F[P] = sub(F[P], "            drawn_index = None if kind != 'entries' else sample[:, self.INDICES]\n",
           "            drawn_index = None if kind != 'entries' else tuple(m[self.INDICES] for m in sample)\n")   # IDIOM
F.write()
