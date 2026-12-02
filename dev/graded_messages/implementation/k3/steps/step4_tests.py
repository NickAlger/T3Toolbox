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
F.write()
