"""K3 part A, step 3's test conversions: the batch-path nodes of plan §1a that step 3's library change makes
convertible (part T's standard: the same samples, W, cases and labels; only the container changes, MADE: the index
made a tuple where it is made, every user of it ragged or the batch).

    python3 step3_tests.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_data_preparation.py'
F[P] = sub(F[P], "                    sample = (np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if kind == 'entries'",
           "                    sample = (tuple(rng.integers(0, N, size=W) for N in SHAPE) if kind == 'entries'")
P = 'tests/test_oracle_data_space.py'
F[P] = sub(F[P], """    \"\"\"Input jets with len(order) jet axes of 2 slots (a line), or an index (d,)+W.\"\"\"
    if kind == 'entries':
        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])""",
           """    \"\"\"Input jets with len(order) jet axes of 2 slots (a line), or an index (d arrays of shape W).\"\"\"
    if kind == 'entries':
        return tuple(rng.integers(0, N, size=W) for N in SHAPE)""")
P = 'tests/test_least_squares_oracle.py'
F[P] = sub(F[P], "        return np.stack([rng.integers(0, N, size=n) for N in SHAPE])",
           "        return tuple(rng.integers(0, N, size=n) for N in SHAPE)")
P = 'tests/test_transposes_typed.py'
F[P] = sub(F[P], "                sample = np.stack([rng.integers(0, n, size=Wn) for n in SHAPE])",
           "                sample = tuple(rng.integers(0, n, size=Wn) for n in SHAPE)")
# IDIOM: the drawn or cut index, member by member
P = 'tests/test_oracle_data_space.py'
F[P] = sub(F[P], "                    sample_cut = sample[:, rest]",
           "                    sample_cut = tuple(a[rest] for a in sample)")
P = 'tests/test_least_squares_oracle.py'
F[P] = sub(F[P], "                        self.assertTrue(np.array_equal(sub.sample, full.sample[:, idx]))",
           "                        self.assertTrue(np.array_equal(sub.sample, tuple(a[idx] for a in full.sample)))")
# EXPECT: a probe full weight given as one array is a wrong container (C2, a TypeError), a change of behaviour
F[P] = sub(F[P], """                    with self.assertRaises(ValueError):
                        b.check(SHAPE)""", """                    wrong_container = kind == 'probe' and label == 'full weight'        # one array (C2)
                    with self.assertRaises(TypeError if wrong_container else ValueError):
                        b.check(SHAPE)""")
# MADE, found by single-file runs on the copy after step 4 (plan §1a's batch paths): the plain-entries index of a ragged
# fit that the uniform side receives packed by pack_batch (pack_index takes the tuple)
P = 'tests/backend/test_uniform_fitting.py'
F[P] = sub(F[P], "            'entries': (idx, np.random.randn(self.W)),",
           "            'entries': (tuple(idx), np.random.randn(self.W)),")
P = 'tests/backend/test_uniform_curvature.py'
F[P] = sub(F[P], "        sample = (np.stack([rng.integers(0, N_, size=W) for N_ in shape]) if kind == 'entries'",
           "        sample = (tuple(rng.integers(0, N_, size=W) for N_ in shape) if kind == 'entries'")
F.write()
