"""K6 part R, step 8: ``tests/test_data_preparation.py`` (K6_DESIGN_NOTE.md §5.1 items 1, 5, 6, 10, 11; §5.2's rows of
this file; decisions 163 (3), 164, 165, 166).

- §5.2's nodes: the old ``kind`` argument's lines go (an unknown kind, the entries kind refused or given jets); the
  no-jets and integer-order rows per face; ``wrong_scales`` carries an exception per row (a wrong container, outer or a
  member's, a ``TypeError`` in ``check_coordinate_scales``' words; decision 166: the container rows for both frontend
  faces); the backend's unchecked short list becomes the counts test's rows (item 10, ``t3_unscale_coordinates``
  included); ``__all__`` the final eleven.
- Decision 164, the fold: part A's ``TestTheKindFirstFunctions`` is folded into the converted classes, every assertion
  that is not a duplicate kept (``K6_partA_HANDOVER.md`` §5): the probe norms given as a list and as a tuple and
  over three stacks; the apply kind of the weighted blocks; the length's forms and the dtype on the probe face; the
  scales given as a tuple; the apply kind of the round trip; the apply face's and float32 scales' precision rows; the
  frontend test (parameters, the backend's arrays per face, the widths, the checker) and the counts test whole, moved
  into ``TestRescaleCoordinates``. Its duplicates go (the rescaled direction, identical to the converted test).
- ``TestTheRaggedOnlyHelpers`` gains the rows of R: D1 (through the checker, the ragged method and both frontend faces),
  D2, S2 and M4 of ``t3_unscale_coordinates``, F3 (decision 163 (3)).

    python3 -B stepR8_tests_data_preparation.py TREE
"""
import sys

from _edit import Files, between, sub

F = Files(sys.argv[1])
P = 'tests/test_data_preparation.py'
t = F[P]

# ------------------------------------------------------------------------------------------------ the module docstring
t = between(t, '1. **The block norms and the equalizing weight** (`TestEqualizing`)', '5. **The uniform twin**', '''\
1. **The block norms and the equalizing weight** (`TestEqualizing`): ``probe_``, ``apply_`` and
   ``entries_data_block_norms`` against ``numpy.linalg.norm`` block by block (probe data as a list and as a tuple),
   in the block shape for every jet shape (as a batch's block weight, its ``check`` accepts them); the weight
   against ``1 / max(x, floor * max(x))``, the floor weight on a zero block, and that the floor is relative.
2. **Rescaling the direction** (`TestRescaleDirection`): ``probe_`` and ``apply_rescale_direction``: the rescaled
   data are the data of the SAME dense tensor at the rescaled input jets (the dense functions), so the unknowns do
   not change; at ``m = 1`` and ``m = 2``, with one length and with one per jet variable; slot ``k`` times
   ``length_1**k_1 ... length_m**k_m``; the length's forms and the dtype on both faces.
3. **Rescaling the coordinates** (`TestRescaleCoordinates`): ``probe_`` and ``apply_rescale_coordinates``: the
   rescaled data are the data of the tensor in the new coordinates; ``t3_unscale_coordinates`` then gives back the
   same data in the original coordinates, at an input jet, for both kinds; the method equals the function; the
   frontend's two give the backend's arrays and refuse wrong scales (a wrong container a ``TypeError``, a wrong count
   or shape a ``ValueError``); per-mode arguments paired by index have one count (a cubic tensor, where a short one
   would be read silently).
4. **The refusals** (`TestTheRaggedOnlyHelpers`): of the kind-first functions, the frontend's two,
   ``check_coordinate_scales`` and ``t3_unscale_coordinates``, each with its whole message and its fix run.
''', 'the module docstring')

# ------------------------------------------------------------------------------------------------------ TestEqualizing
t = between(t, '    def test_the_block_norms_are_the_norms_of_the_blocks(self):\n',
            '    def test_the_equalizing_weight_is_the_filtered_inverse(self):\n', '''\
    def test_the_block_norms_are_the_norms_of_the_blocks(self):
        """Each entry the root of the sum of squares of its block, over every axis after the jet axes: an array, of
        probe data given as a list or as a tuple too."""
        rng = np.random.default_rng(1)
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for W in ((7,), (), (2, 3)):
                    y = random_data(rng, kind, order, W)
                    for container in ((list, tuple) if kind == 'probe' else (None,)):
                        given = y if container is None else container(y)
                        norms = (prep.entries_data_block_norms(given) if kind == 'entries'
                                 else BLOCK_NORMS[kind](order, given))
                        rows = [norms[i] for i in range(D)] if kind == 'probe' else [norms]
                        with self.subTest(kind=kind, order=order, W=W,
                                          container=None if container is None else container.__name__):
                            self.assertIsInstance(norms, np.ndarray)
                            for norms_F, y_FX in zip(rows, per_mode(kind, y)):
                                for k in np.ndindex(*F_of(order)):          # with no jets, the one block ()
                                    self.assertLessEqual(abs(float(norms_F[k]) - np.linalg.norm(y_FX[k])),
                                                         TOL * np.linalg.norm(y_FX[k]))
        with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
            prep.apply_data_block_norms(1, np.zeros((2, 7)))

''', 'TestEqualizing: the norms')
t = between(t, '    def test_the_weighted_blocks_of_real_data_have_norm_one(self):\n        rng = np.random.default_rng(3)\n',
            '\n\nclass TestRescaleDirection(unittest.TestCase):\n', '''\
    def test_the_weighted_blocks_of_real_data_have_norm_one(self):
        rng = np.random.default_rng(3)
        T = rng.standard_normal(SHAPE)
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        pp = [1e-2 * rng.standard_normal((7, N)) for N in SHAPE]
        qq = [1e-1 * rng.standard_normal((7, N)) for N in SHAPE]
        for order, sample in (((2,), jets.affine_jet(ww, pp)), ((1, 1), jets.affine_jet(ww, pp, qq))):
            for kind in ('probe', 'apply'):
                y = dense_sample(kind, T, sample, order)
                weight = prep.equalizing_weight(BLOCK_NORMS[kind](order, y))
                if kind == 'probe':
                    weighted = [weight[i].reshape(F_of(order) + (1, 1)) * y[i] for i in range(D)]
                else:
                    weighted = weight.reshape(F_of(order) + (1,)) * y
                with self.subTest(kind=kind, order=order):
                    self.assertLessEqual(np.abs(BLOCK_NORMS[kind](order, weighted) - 1.0).max(), TOL)
''', 'TestEqualizing: the weighted blocks, both kinds')

# ------------------------------------------------------------------------------------------------ TestRescaleDirection
t = between(t, '    def test_the_length_may_be_a_zero_dimensional_array_or_a_sequence(self):\n',
            '    def test_the_dtype_is_kept(self):\n', '''\
    def test_the_length_may_be_a_zero_dimensional_array_or_a_sequence(self):
        """One number, a 0-d array, a list, a tuple or a 1-d array of ``m`` lengths: the same arrays, on both faces;
        each array in its own floating precision; any other shape of the length raises."""
        rng = np.random.default_rng(14)
        for kind in ('probe', 'apply'):
            sample, y = random_sample(rng, kind, (2,)), random_data(rng, kind, (2,))
            sample_a, y_a = RESCALE_DIRECTION[kind]((2,), sample, y, 3.0)
            for length in (np.asarray(3.0), [3.0], (3.0,), np.array([3.0])):
                sample_b, y_b = RESCALE_DIRECTION[kind]((2,), sample, y, length)
                with self.subTest(kind=kind, length=repr(length)):
                    self.assertTrue(same_values(sample_a, sample_b) and same_values(y_a, y_b))
            y32 = [a.astype(np.float32) for a in y] if kind == 'probe' else y.astype(np.float32)
            sample_c, y_c = RESCALE_DIRECTION[kind]((2,), sample, y32, np.asarray(3.0))
            with self.subTest(kind=kind, dtype='float32 data'):                 # each in its own array's dtype
                self.assertEqual({a.dtype for a in per_mode(kind, y_c)}, {np.dtype(np.float32)})
                self.assertEqual({w.dtype for w in sample_c}, {np.dtype(np.float64)})
            for bad in ((2.0, 3.0), np.ones((1, 1)), [[2.0]]):
                with self.subTest(kind=kind, bad=repr(bad)):
                    with self.assertRaisesRegex(ValueError, 'length is one number, or one per jet variable'):
                        RESCALE_DIRECTION[kind]((2,), sample, y, bad)
        with self.assertRaisesRegex(ValueError, 'length is one number, or one per jet variable'):
            prep.apply_rescale_direction((1, 2), random_sample(rng, 'apply', (1, 2)),
                                         random_data(rng, 'apply', (1, 2)), (2.0, 3.0, 4.0))

    def test_no_jets_and_an_integer_order_raise(self):
        """With no jet variable a sample has no direction; the jet shape is a tuple. On both faces."""
        rng = np.random.default_rng(6)
        for kind in ('probe', 'apply'):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, 'at least one jet variable'):
                    RESCALE_DIRECTION[kind]((), random_sample(rng, kind, ()), random_data(rng, kind, ()), 2.0)
                with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
                    RESCALE_DIRECTION[kind](1, random_sample(rng, kind, (1,)), random_data(rng, kind, (1,)), 2.0)

''', 'TestRescaleDirection: the length, no jets')

# ---------------------------------------------------------------------------------------------- TestRescaleCoordinates
t = between(t, '''                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, dense, sample, order)
                sample_rescaled, y_rescaled = RESCALE_COORDINATES[kind](order, sample, y, self.scales)
''', '    def test_unscale_is_the_dense_tensor_scaled_along_every_mode(self):\n', '''\
                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, dense, sample, order)
                for given_scales in (self.scales, tuple(self.scales)):
                    sample_rescaled, y_rescaled = RESCALE_COORDINATES[kind](order, sample, y, given_scales)
                    with self.subTest(kind=kind, order=order, scales=type(given_scales).__name__):
                        self.assertEqual((type(sample_rescaled), len(sample_rescaled)), (tuple, D))
                        for i in range(D):                                      # every slot of every input jet
                            self.assertLessEqual(relerr(sample_rescaled[i], sample[i] * self.scales[i]), TOL)
                        reference = dense_sample(kind, dense_rescaled, sample_rescaled, order)
                        for a_FX, b_FX in zip(per_mode(kind, y_rescaled), per_mode(kind, reference)):
                            self.assertLessEqual(relerr(a_FX, b_FX), 1e-11)
                        if kind == 'apply':
                            self.assertIs(y_rescaled, y)                                # a number per sample: unchanged
                        else:
                            self.assertEqual((type(y_rescaled), len(y_rescaled)), (tuple, D))
                            for i in range(D):
                                self.assertLessEqual(relerr(y_rescaled[i], y[i] / self.scales[i]), TOL)

    def test_rescale_then_unscale_gives_back_the_data_in_the_original_coordinates(self):
        """The round trip of a fit, for both kinds: rescale the sample and the data; the tensor that fits them,
        unscaled, has the original data at the original sample, an input jet included, and is the original tensor."""
        rng = self.rng
        for kind in ('probe', 'apply'):
            for order in ((), (2,), (1, 2)):
                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, self.x.to_dense(), sample, order)
                sample_rescaled, y_rescaled = RESCALE_COORDINATES[kind](order, sample, y, self.scales)
                # x_rescaled fits the rescaled problem exactly (checked through the frontend's own probe with no jets)
                if kind == 'probe' and order == ():
                    for a, b in zip(self.x_rescaled.probe(list(sample_rescaled)), y_rescaled):
                        self.assertLessEqual(relerr(a, b), 1e-11)
                fitted = dense_sample(kind, self.x_rescaled.to_dense(), sample_rescaled, order)
                for a, b in zip(per_mode(kind, fitted), per_mode(kind, y_rescaled)):
                    self.assertLessEqual(relerr(a, b), 1e-11)
                # ... and unscaled it has the original data at the original sample
                unscaled = prep.t3_unscale_coordinates(self.x_rescaled.data, self.scales)
                back = dense_sample(kind, t3.TuckerTensorTrain(*unscaled).to_dense(), sample, order)
                with self.subTest(kind=kind, order=order):
                    for a_FX, y_FX in zip(per_mode(kind, back), per_mode(kind, y)):
                        self.assertLessEqual(relerr(a_FX, y_FX), 1e-11)
                    self.assertLessEqual(relerr(t3.TuckerTensorTrain(*unscaled).to_dense(), self.x.to_dense()), 1e-11)

''', 'TestRescaleCoordinates: the scales as a tuple; the round trip, both kinds')

t = between(t, '    def wrong_scales(self):\n', '    def test_check_coordinate_scales_looks_at_no_value(self):\n', '''\
    def wrong_scales(self):
        """(wrong scales, the exception, the message's pattern): each wrong form of ``scales`` for the mode sizes
        ``SHAPE``. A wrong container, the outer one or a member's, is a ``TypeError`` (the whole message: the outer
        one names the ragged form's converter); a wrong count or shape a ``ValueError``."""
        s = self.scales
        head = 'scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,))'
        unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got '
        whole = lambda words: '^' + re.escape(words) + '$'
        return (
            (s[:2], ValueError, 'one array per mode .*got length 2'),                     # a wrong count
            (s + s[:1], ValueError, 'one array per mode .*got length 4'),
            (np.ones(3), TypeError, whole(head + unpack + 'one array (packed)')),           # one number per mode
            (np.ones((3, 6)), TypeError, whole(head + unpack + 'one array (packed)')),      # packed to (d, N)
            (ut3.PackedVectors.pack(s), TypeError,                                          # the frontend's packed form
             whole(head + '; got a PackedVectors (its .unpack() is the ragged form)')),
            ([s[0], np.ones(1), s[2]], ValueError, r'scales\\[1\\] has shape \\(1,\\); expected \\(N_1,\\) = \\(5,\\)'),
            ([s[0], np.ones(6), s[2]], ValueError, r'scales\\[1\\] has shape \\(6,\\)'),  # a wrong length for the mode
            ([s[0], 2.0, s[2]], ValueError, r'scales\\[1\\] has shape \\(\\)'),           # a wrong rank: a number
            ([s[0], np.ones((1, 5)), s[2]], ValueError, r'scales\\[1\\] has shape \\(1, 5\\)'),   # two axes
            ([s[0], [1.0] * 5, s[2]], TypeError, whole('scales[1] is one array of shape (N_1,) = (5,); got a list')),
            ([s[0], tuple(s[1]), s[2]], TypeError, whole('scales[1] is one array of shape (N_1,) = (5,); got a tuple')),
        )

    def test_check_coordinate_scales_passes_good_scales_and_raises_on_each_wrong_form(self):
        s = self.scales
        self.assertIsNone(prep.check_coordinate_scales(s, SHAPE))
        self.assertIsNone(prep.check_coordinate_scales(tuple(s), list(SHAPE)))
        self.assertIsNone(prep.check_coordinate_scales([x.astype(np.float32) for x in s], SHAPE))
        self.assertIsNone(prep.check_coordinate_scales([np.ones(2)], (2,)))               # one mode
        for bad, error, pattern in self.wrong_scales():
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(error, pattern):
                    prep.check_coordinate_scales(bad, SHAPE)

''', 'TestRescaleCoordinates: wrong_scales with an exception per row')

t = between(t, '    def test_the_backend_functions_do_not_check_scales(self):\n',
            '    def test_the_methods_raise_on_scales_of_the_wrong_form(self):\n', '''\
    def test_the_backend_functions_do_not_check_scales(self):
        """Checkers, not guarantees: the backend functions read the container and the count of ``scales`` (a short
        list is refused: ``test_the_counts_of_the_per_mode_arguments_paired_by_index``), not its widths. What a scale
        of length 1 silently does, as the docstrings say: it is broadcast over its mode."""
        rng, s = self.rng, self.scales
        ww = random_sample(rng, 'apply', ())
        broadcast = [s[0], np.array([3.0]), s[2]]
        with self.assertRaises(ValueError):
            prep.check_coordinate_scales(broadcast, SHAPE)
        scaled, _ = prep.apply_rescale_coordinates((), ww, np.zeros(7), broadcast)
        self.assertLessEqual(relerr(scaled[1], 3.0 * ww[1]), TOL)
        self.assertLessEqual(relerr(prep.t3_unscale_coordinates(self.x.data, broadcast)[0][1],
                                    3.0 * self.x.tucker_cores[1]), TOL)

    def test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays(self):
        """``fitting.probe_rescale_coordinates`` and ``fitting.apply_rescale_coordinates`` are the frontend's own: the
        backend's parameters; each wrong form of the scales raises (a wrong container a ``TypeError``, a wrong count,
        length or rank a ``ValueError``, a length of 1 included, where the backend function broadcasts), in safe and
        in unsafe mode (structural), through ``check_coordinate_scales``, with the mode sizes read off the sample; on
        good input, the backend function's arrays exactly (the probe face's of the probe face, the apply face's of the
        apply face: the same object ``y`` for apply)."""
        rng = self.rng
        for kind in ('probe', 'apply'):
            front, back = FRONTEND_RESCALE_COORDINATES[kind], RESCALE_COORDINATES[kind]
            with self.subTest(kind=kind, check='parameters'):
                self.assertIsNot(front, back)
                self.assertEqual(front.__module__, 't3toolbox.fitting')
                self.assertEqual(list(inspect.signature(front).parameters), list(inspect.signature(back).parameters))
            for order in ((), (2,), (1, 2)):
                sample, y = random_sample(rng, kind, order), random_data(rng, kind, order)
                reference = back(order, sample, y, self.scales)
                for mode in ('safe', 'unsafe'):
                    with self.subTest(kind=kind, order=order, mode=mode):
                        if mode == 'safe':
                            out = front(order, sample, y, self.scales)
                        else:
                            with safety.unsafe():
                                out = front(order, sample, y, tuple(self.scales))
                        self.assertTrue(same_values(out, reference))
                        self.assertEqual(type(out[1]), type(reference[1]))
                        if kind == 'apply':
                            self.assertIs(out[1], y)
                        for bad, error, pattern in self.wrong_scales():
                            with self.subTest(kind=kind, order=order, mode=mode, pattern=pattern):
                                with self.assertRaisesRegex(error, pattern):
                                    if mode == 'safe':
                                        front(order, sample, y, bad)
                                    else:
                                        with safety.unsafe():
                                            front(order, sample, y, bad)
            ww = random_sample(rng, kind, ())
            with self.subTest(kind=kind, check='the backend function broadcasts a length of 1, with no error'):
                back((), ww, random_data(rng, kind, ()), [self.scales[0], np.ones(1), self.scales[2]])
            with self.subTest(kind=kind, check='the widths are read off the sample'):
                with self.assertRaisesRegex(ValueError, r'scales\\[0\\] has shape \\(5,\\); expected \\(N_0,\\) = \\(4,\\)'):
                    front((), ww, random_data(rng, kind, ()), [np.ones(5), np.ones(5), np.ones(6)])
            with self.subTest(kind=kind, check='through the backend checker'):
                with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
                    with self.assertRaisesRegex(ValueError, 'the checker'):
                        front((), ww, random_data(rng, kind, ()), self.scales)

    def test_the_counts_of_the_per_mode_arguments_paired_by_index(self):
        """A cubic tensor, where every mode has the same size: a ``y`` missing a mode would be paired with the wrong
        scales, silently (a coincidence of sizes), and a short list of scales would drop Tucker cores. Every function
        that pairs per-mode sequences by index refuses another count, naming the two that disagree; the frontend's
        probe face also reads ``y``'s widths against the sample's (on a tensor whose modes differ)."""
        rng = np.random.default_rng(38)
        cube = (5, 5, 5)
        order = (1,)
        sample = [rng.standard_normal((2, 7, N)) for N in cube]
        y = [rng.standard_normal((2, 7, N)) for N in cube]
        ya = rng.standard_normal((2, 7))
        scales = [0.5 + rng.random(N) for N in cube]
        x = t3.TuckerTensorTrain.randn(cube, (2, 3, 2), (1, 2, 2, 1))
        paired = 'they are paired mode by mode'
        rows = [
            ('probe y one mode short', lambda: prep.probe_rescale_coordinates(order, sample, y[1:], scales),
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired),
            ('probe the sample one mode short', lambda: prep.probe_rescale_coordinates(order, sample[:2], y, scales),
             'probe_rescale_coordinates: y has 3 arrays (modes) but sample has 2; ' + paired),
            ('probe scales one mode short', lambda: prep.probe_rescale_coordinates(order, sample, y, scales[:2]),
             'probe_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired),
            ('apply scales one mode short', lambda: prep.apply_rescale_coordinates(order, sample, ya, scales[:2]),
             'apply_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired),
            ('frontend probe y one mode short', lambda: fitting.probe_rescale_coordinates(order, sample, y[1:], scales),
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired),
            ('t3_unscale_coordinates scales one mode short', lambda: prep.t3_unscale_coordinates(x.data, scales[:2]),
             't3_unscale_coordinates: scales has 2 arrays (modes) but x[0] (the Tucker cores) has 3; ' + paired),
        ]
        for label, call, words in rows:
            with self.subTest(row=label):
                with self.assertRaisesRegex(ValueError, '^' + re.escape(words) + '$'):
                    call()
        self.assertEqual(len(prep.t3_unscale_coordinates(x.data, scales)[0]), 3)          # the fix: every mode
        sample = [rng.standard_normal((2, 7, N)) for N in SHAPE]
        y = [rng.standard_normal((2, 7, N)) for N in SHAPE]
        scales = [0.5 + rng.random(N) for N in SHAPE]
        with self.assertRaisesRegex(ValueError, '^' + re.escape(
                'probe_rescale_coordinates: y (mode 0) has shape (2, 7, 5), whose last axis is not the mode size of '
                'the sample there, N_0 = 4') + '$'):
            fitting.probe_rescale_coordinates(order, sample, [y[1], y[0], y[2]], scales)
        self.assertTrue(same_values(fitting.probe_rescale_coordinates(order, sample, y, scales),      # in their order
                                    prep.probe_rescale_coordinates(order, sample, y, scales)))

''', 'TestRescaleCoordinates: the backend unchecked; the frontend and the counts, folded')

t = sub(t, '''        with self.subTest(layout='TuckerTensorTrain'):
            for bad, pattern in self.wrong_scales():
                with self.assertRaisesRegex(ValueError, pattern):
                    x.unscale_coordinates(bad)
''', '''        with self.subTest(layout='TuckerTensorTrain'):
            for bad, error, pattern in self.wrong_scales():
                with self.assertRaisesRegex(error, pattern):
                    x.unscale_coordinates(bad)
''', 'the methods: an exception per row')

t = between(t, '    def test_entries_an_unknown_kind_and_an_integer_order_raise(self):\n',
            '    def test_the_result_has_the_lower_precision_of_the_arrays_that_meet(self):\n', '''\
    def test_an_integer_order_raises(self):
        """The jet shape is a tuple, on both faces of both tiers (the frontend's after its own checks pass)."""
        sample = random_sample(self.rng, 'probe', ())
        y = [np.zeros((7, N)) for N in SHAPE]
        for face, call in (('probe', lambda: prep.probe_rescale_coordinates(0, sample, y, self.scales)),
                           ('apply', lambda: prep.apply_rescale_coordinates(0, sample, np.zeros(7), self.scales)),
                           ('fitting.probe', lambda: fitting.probe_rescale_coordinates(0, sample, y, self.scales)),
                           ('fitting.apply',
                            lambda: fitting.apply_rescale_coordinates(0, sample, np.zeros(7), self.scales))):
            with self.subTest(face=face):
                with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
                    call()

''', 'TestRescaleCoordinates: the integer order per face')

t = sub(t, '''        ww_rescaled, y_rescaled = prep.probe_rescale_coordinates((), ww, y, self.scales)          # scales: float64
        self.assertEqual({w.dtype for w in ww_rescaled}, {np.dtype(np.float32)})
        self.assertEqual({a.dtype for a in y_rescaled}, {np.dtype(np.float64)})
        scales32 = [s.astype(np.float32) for s in self.scales]
        unscaled = prep.t3_unscale_coordinates(self.x.data, scales32)
''', '''        ww_rescaled, y_rescaled = prep.probe_rescale_coordinates((), ww, y, self.scales)          # scales: float64
        self.assertEqual({w.dtype for w in ww_rescaled}, {np.dtype(np.float32)})
        self.assertEqual({a.dtype for a in y_rescaled}, {np.dtype(np.float64)})
        scales32 = [s.astype(np.float32) for s in self.scales]
        _, y_rescaled = prep.probe_rescale_coordinates((), ww, y, scales32)                      # y meets the scales
        self.assertEqual({a.dtype for a in y_rescaled}, {np.dtype(np.float32)})
        ww_rescaled, y_apply = prep.apply_rescale_coordinates((), ww, np.ones(7), self.scales)   # y as given
        self.assertEqual(({w.dtype for w in ww_rescaled}, y_apply.dtype),
                         ({np.dtype(np.float32)}, np.dtype(np.float64)))
        unscaled = prep.t3_unscale_coordinates(self.x.data, scales32)
''', 'TestRescaleCoordinates: the precision rows of both faces')

# ------------------------------------------------------------------ the fold: TestTheKindFirstFunctions and its dicts go
t = sub(t, '''    return np.array_equal(np.asarray(a), np.asarray(b))
''', '''    if hasattr(a, 'data') and not isinstance(a, np.ndarray):                # a tensor: its cores
        return same_values(a.data, b.data)
    return np.array_equal(np.asarray(a), np.asarray(b))
''', 'same_values reads a tensor by its cores')
t = between(t, "NORMS = {'probe': lambda order, y: prep.probe_data_block_norms(order, y),\n",
            'class TestTheRaggedOnlyHelpers(unittest.TestCase):\n', '', 'the fold: part A\'s class goes')

# ---------------------------------------------------------------------------------------------- TestTheRaggedOnlyHelpers
t = sub(t, '''    """The refusals of the kind-first functions of this module and of the frontend's two (``k6/prose_edits.md`` §0, rows
    J1 to J5, J7 to J10, the counts of S2, F1's sample rows and F2): the exception type and the whole message, and each
    named fix run to its end against the ragged call it names (equal values). A packed array with ``nan`` and ``inf``
    in its padding is refused, and the fix, ``unpack_vectors``, gives the clean call's values."""
''', '''    """The refusals of the kind-first functions of this module, of the frontend's two, of ``check_coordinate_scales``
    and of ``t3_unscale_coordinates`` (``k6/prose_edits.md`` §0, rows J1 to J5, J7 to J10, S2, F1 to F3, D1, D2, M4):
    the exception type and the whole message, and each named fix run to its end against the ragged call it names
    (equal values). A packed array with ``nan`` and ``inf`` in its padding is refused, and the fix,
    ``unpack_vectors``, gives the clean call's values."""
''', 'TestTheRaggedOnlyHelpers: the docstring')
t = sub(t, '''                         TypeError, '%s: sample is a tuple or a list of d arrays, one per mode' % short + unpack +
                         'one array (packed)', None, None))
        return rows
''', '''                         TypeError, '%s: sample is a tuple or a list of d arrays, one per mode' % short + unpack +
                         'one array (packed)', None, None))
        # F3: the frontend reads the form of the sample's members before their widths (a number there)
        for name, f, v in (('probe_rescale_coordinates', fitting.probe_rescale_coordinates, y),
                           ('apply_rescale_coordinates', fitting.apply_rescale_coordinates, ya)):
            rows.append(('F3 fitting.%s a number in the sample' % name,
                         lambda f=f, v=v: f(order, [ww[0], 3.0, ww[2]], v, scales), ValueError,
                         '%s: sample (mode 1) has shape (); an input jet has at least one axis, its mode edge last'
                         % name,
                         lambda f=f, v=v: f(order, ww, v, scales),
                         lambda name=name, v=v: getattr(prep, name)(order, ww, v, scales)))
        # D1: the scales' containers, through the checker and the three functions that call it
        np.random.seed(39)
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)
        head = 'scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,))'
        for name, f in (('check_coordinate_scales', lambda s: prep.check_coordinate_scales(s, SHAPE)),
                        ('TuckerTensorTrain.unscale_coordinates', lambda s: x.unscale_coordinates(s)),
                        ('fitting.probe_rescale_coordinates',
                         lambda s: fitting.probe_rescale_coordinates(order, ww, y, s)),
                        ('fitting.apply_rescale_coordinates',
                         lambda s: fitting.apply_rescale_coordinates(order, ww, ya, s))):
            member = 'scales[1] is one array of shape (N_1,) = (5,); got a '
            rows += [
                ('D1 %s the scales packed' % name, lambda f=f: f(packed_s), TypeError,
                 head + unpack + 'one array (packed)',
                 lambda f=f: f(packing.unpack_vectors(packed_s, SHAPE)), lambda f=f: f(scales)),
                ('D1 %s the scales a PackedVectors' % name, lambda f=f: f(pv_s), TypeError, head + pv_unpack,
                 lambda f=f: f(pv_s.unpack()), lambda f=f: f(scales)),
                ('D1 %s the scales a dict' % name, lambda f=f: f(dict(enumerate(scales))), TypeError,
                 head + unpack + 'a dict', None, None),
                ('D1 %s the scales a number' % name, lambda f=f: f(2.0), TypeError, head + unpack + 'a float',
                 None, None),
                ('D1 %s a member a list' % name, lambda f=f: f([scales[0], list(scales[1]), scales[2]]), TypeError,
                 member + 'list', lambda f=f: f([scales[0], np.asarray(list(scales[1])), scales[2]]),
                 lambda f=f: f(scales)),
                ('D1 %s a member a tuple' % name, lambda f=f: f([scales[0], tuple(scales[1]), scales[2]]), TypeError,
                 member + 'tuple', None, None),
                ('D1 %s a member a PackedVectors' % name,
                 lambda f=f: f([scales[0], ut3.PackedVectors.pack([scales[1]]), scales[2]]), TypeError,
                 member + 'PackedVectors', None, None),
                ('D1 %s one short (a ValueError, as before)' % name, lambda f=f: f(scales[:2]), ValueError,
                 head + '; got length 2', None, None),
            ]
        # D2, S2, M4: t3_unscale_coordinates reads the scales' container and count, and the tensor's layer
        unscale = lambda s, data=x.data: prep.t3_unscale_coordinates(data, s)
        head = 't3_unscale_coordinates: scales is a tuple or a list of d arrays, one per mode'
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        rows += [
            ('D2 t3_unscale_coordinates the scales packed', lambda: unscale(packed_s), TypeError,
             head + unpack + 'one array (packed)', lambda: unscale(packing.unpack_vectors(packed_s, SHAPE)),
             lambda: unscale(scales)),
            ('D2 t3_unscale_coordinates the scales a PackedVectors', lambda: unscale(pv_s), TypeError,
             head + pv_unpack, lambda: unscale(pv_s.unpack()), lambda: unscale(scales)),
            ('D2 t3_unscale_coordinates the scales empty', lambda: unscale([]), ValueError,
             't3_unscale_coordinates: scales has no mode (an empty list)', None, None),
            ('S2 t3_unscale_coordinates the scales one mode short', lambda: unscale(scales[:2]), ValueError,
             't3_unscale_coordinates: scales has 2 arrays (modes) but x[0] (the Tucker cores) has 3; they are paired '
             'mode by mode', None, None),
            ('M4 t3_unscale_coordinates a uniform x', lambda: unscale(scales, ux.data), TypeError,
             "t3_unscale_coordinates is the ragged layer's function: x is a TuckerTensorTrain's .data (tuples of "
             'cores); got a uniform one (supercores); for a uniform tensor call ut3_unscale_coordinates',
             lambda: np.allclose(ut3_conversions.ut3_to_dense(prep.ut3_unscale_coordinates(
                 ux.data, packing.pack_vectors(scales, N=ux.N))), t3.TuckerTensorTrain(*unscale(scales)).to_dense()),
             lambda: True),                                                  # the twin's dense tensor, the same
        ]
        return rows
''', 'TestTheRaggedOnlyHelpers: the rows of part R')
# --------------------------------------------------------------------------------------------------------- the names
t = sub(t, '''                'data_block_norms',
                'probe_data_block_norms',
                'apply_data_block_norms',
                'entries_data_block_norms',
                'equalizing_weight',
                'rescale_direction',
                'probe_rescale_direction',
                'apply_rescale_direction',
                'rescale_coordinates',
                'probe_rescale_coordinates',
''', '''                'probe_data_block_norms',
                'apply_data_block_norms',
                'entries_data_block_norms',
                'equalizing_weight',
                'probe_rescale_direction',
                'apply_rescale_direction',
                'probe_rescale_coordinates',
''', 'TestPublicNames: the final eleven')
F[P] = t
F.write()
