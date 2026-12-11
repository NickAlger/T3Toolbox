"""K6 part R, step 9: ``tests/test_jets.py`` (K6_DESIGN_NOTE.md §5.1 items 1 (the C rows), 2, 6; §5.2's rows of this
file; decisions 164, 165).

- §5.2's nodes: ``test_slot_by_slot_and_the_round_trip`` loses the entries kind's cases (no successor: the data are
  given to a fit as they are); ``test_the_dtype_is_kept_and_an_unknown_kind_raises`` keeps its dtype rows and loses
  the kind row (renamed ``test_the_dtype_is_kept``); ``TestFrontendReach::test_the_names_of_t3toolbox_fitting`` loses
  the old names and today's own ``rescale_coordinates`` (the kind-first names are its sibling test's).
- Decision 164, the fold: ``TestTheKindFirstConverters``' value tests go into ``TestDerivativeData``, every assertion
  that is not a duplicate kept (``K6_partA_HANDOVER.md`` §5): the probe kind of the analytic function; the probe
  object as a tuple and as a list, and the converters' return types, slot by slot; the dtype test whole. Its
  duplicates (the polynomial, the dense tensor's outputs) go. ``test_the_refusals`` stays where it is.
- Decision 165: the docstrings that name the old functions name the new.
- New: ``TestTheModule::test_the_kind_switched_helpers_are_gone`` (item 6: the five old names in no module, the
  private helpers of the kind gone, the four converters in ``__all__``); ``TestTheCarriedRefusals`` (item 1's C rows:
  K1's functions in ``packing``'s words, a ``PackedVectors`` refused everywhere, every fix run).

    python3 -B stepR9_tests_jets.py TREE
"""
import sys

from _edit import Files, between, sub

F = Files(sys.argv[1])
P = 'tests/test_jets.py'
t = F[P]

# ------------------------------------------------------------------------------------------------ the module docstring
t = between(t, '4. **Derivative data** (`TestDerivativeData`)', '6. **The reach from the frontend**', '''\
4. **Derivative data** (`TestDerivativeData`): the four converters (``probe_`` and ``apply_derivatives_to_taylor``,
   ``probe_`` and ``apply_taylor_to_derivatives``) against mixed partial derivatives of a known polynomial in two
   variables (``numpy.polynomial.polyder`` along each axis), against an analytic function (the probe kind with one
   exponent per coordinate), and against derivatives of the dense tensor's outputs; slot by slot against the
   factorials written out, and the round trip (a probe object given as a list or a tuple comes back a tuple); the
   dtype; the block weight ``k_1! ... k_m!`` when none is given, for apply ``F`` and for probe ``(d,) + F``. The
   entries kind has no jets and no converter. The converters' refusals (`TestTheKindFirstConverters`) and those of
   K1's functions, a ``PackedVectors`` refused everywhere (`TestTheCarriedRefusals`), each with its whole message and
   its fix run.
5. **The module** (`TestTheModule`): the validators of ``pp`` are gone, and so are the kind-switched helpers of
   earlier builds; every public function has an example. (The checkers of a sample and its data are
   :py:mod:`~t3toolbox.backend.packing`'s, tested in ``tests/test_packing.py``.)
''', 'the module docstring')

# -------------------------------------------------------------------------------------------------- TestDerivativeData
t = sub(t, '''        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((3, 4), taylor), derivatives), TOL)

    def test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables(self):
        """A known polynomial ``p(s_1, s_2) = sum_k c[k] s_1^k_1 s_2^k_2`` (a matrix of coefficients per sample):
        its mixed partial derivatives at 0 are taken here by ``numpy.polynomial.polynomial.polyder`` along each axis
        in turn, and ``taylor_to_derivatives`` of the coefficients must be them; ``derivatives_to_taylor`` the
        reverse. For apply and for probe."""
''', '''        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((3, 4), taylor), derivatives), TOL)
        exponents = [np.linspace(-1.5, 2.0, N) for N in SHAPE]                  # one exponent per coordinate
        derivatives = [np.array([e ** t for t in range(5)]) for e in exponents]                 # F + (Ni,)
        taylor = [np.array([e ** t / math.factorial(t) for t in range(5)]) for e in exponents]
        for i, (got_t, got_d) in enumerate(zip(jets.probe_derivatives_to_taylor((4,), derivatives),
                                               jets.probe_taylor_to_derivatives((4,), taylor))):
            with self.subTest(mode=i):
                self.assertLessEqual(relerr(got_t, taylor[i]), TOL)
                self.assertLessEqual(relerr(got_d, derivatives[i]), TOL)

    def test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables(self):
        """A known polynomial ``p(s_1, s_2) = sum_k c[k] s_1^k_1 s_2^k_2`` (a matrix of coefficients per sample):
        its mixed partial derivatives at 0 are taken here by ``numpy.polynomial.polynomial.polyder`` along each axis
        in turn, and ``probe_`` or ``apply_taylor_to_derivatives`` of the coefficients must be them;
        ``probe_`` or ``apply_derivatives_to_taylor`` the reverse. For apply and for probe."""
''', 'TestDerivativeData: the analytic function, the probe kind; the polynomials docstring')
t = sub(t, '''    def test_an_analytic_function(self):
        """``exp(a s)``: derivatives ``a**t``, Taylor coefficients ``a**t / t!``; and ``exp(a s_1 + b s_2)``: mixed
        derivatives ``a**k_1 b**k_2``, Taylor coefficients ``a**k_1 b**k_2 / (k_1! k_2!)``."""
''', '''    def test_an_analytic_function(self):
        """``exp(a s)``: derivatives ``a**t``, Taylor coefficients ``a**t / t!``; and ``exp(a s_1 + b s_2)``: mixed
        derivatives ``a**k_1 b**k_2``, Taylor coefficients ``a**k_1 b**k_2 / (k_1! k_2!)``. The apply kind's one array,
        and the probe kind with one exponent per coordinate of each mode (``F + (Ni,)``)."""
''', 'TestDerivativeData: the analytic functions docstring')
t = sub(t, '''        same outputs along ``ww + s pp`` are taken here from an interpolating polynomial, by ``numpy.polynomial``;
        ``derivatives_to_taylor`` of them must be the library's jets, and ``taylor_to_derivatives`` the reverse."""
''', '''        same outputs along ``ww + s pp`` are taken here from an interpolating polynomial, by ``numpy.polynomial``;
        ``probe_`` or ``apply_derivatives_to_taylor`` of them must be the library's jets, and ``probe_`` or
        ``apply_taylor_to_derivatives`` the reverse."""
''', 'TestDerivativeData: the dense tensors outputs, the docstring')
t = between(t, '    def test_slot_by_slot_and_the_round_trip(self):\n        rng = np.random.default_rng(7)\n',
            '    def test_no_weight_returns_the_factorials(self):\n', '''\
    def test_slot_by_slot_and_the_round_trip(self):
        """Slot ``k`` divided (to Taylor) or multiplied (to derivatives) by ``k_1! ... k_m!``, written out with
        ``math.factorial``, at every jet shape and stack; the round trip; with no jets the arrays as given. A probe
        object in a tuple or a list comes back a tuple of ``d`` arrays, the apply kind's one array an array. The
        entries kind has no jets and no converter (its data are given to a fit as they are)."""
        rng = np.random.default_rng(7)
        for kind, order, W, extra in CASES:
            if kind == 'entries':
                continue
            jet = random_jet(rng, kind, order, W, extra)
            for container in ((list, tuple) if kind == 'probe' else (None,)):
                given = jet if container is None else container(jet)
                taylor, derivatives = TO_TAYLOR[kind](order, given), TO_DERIVATIVES[kind](order, given)
                back = TO_DERIVATIVES[kind](order, taylor)
                with self.subTest(kind=kind, order=order, W=W, extra=extra,
                                  container=None if container is None else container.__name__):
                    if kind == 'probe':
                        self.assertEqual((type(taylor), len(taylor)), (tuple, D))
                        self.assertEqual((type(derivatives), len(derivatives)), (tuple, D))
                    else:
                        self.assertIsInstance(taylor, np.ndarray)
                        self.assertIsInstance(derivatives, np.ndarray)
                    for x_FX, taylor_FX, derivatives_FX, back_FX in zip(
                            per_mode(kind, jet), per_mode(kind, taylor), per_mode(kind, derivatives),
                            per_mode(kind, back)):
                        self.assertEqual((taylor_FX.shape, derivatives_FX.shape), (x_FX.shape, x_FX.shape))
                        self.assertLessEqual(relerr(back_FX, x_FX), TOL)
                        if order == ():
                            self.assertTrue(np.array_equal(taylor_FX, x_FX))
                            self.assertTrue(np.array_equal(derivatives_FX, x_FX))
                        for k in (np.ndindex(*F_of(order)) if order else ()):
                            factor = math.prod(math.factorial(k_j) for k_j in k)
                            self.assertLessEqual(relerr(taylor_FX[k], x_FX[k] / factor), TOL)
                            self.assertLessEqual(relerr(derivatives_FX[k], x_FX[k] * factor), TOL)

''', 'TestDerivativeData: slot by slot, the entries kind gone, the containers folded')
t = between(t, '    def test_the_dtype_is_kept_and_an_unknown_kind_raises(self):\n', '\n\ndef same_values(a, b):\n', '''\
    def test_the_dtype_is_kept(self):
        y32 = np.ones((4, 3), dtype=np.float32)
        y, block, validation = jets.prepare_apply_derivative_data((3,), y32, validation=y32)
        self.assertEqual((y.dtype, block.dtype, validation.dtype), (np.float32,) * 3)
        self.assertEqual(jets.apply_taylor_to_derivatives((3,), y32).dtype, np.float32)
        self.assertEqual(jets.derivative_block_weight_to_taylor((3,), np.ones(4, dtype=np.float32)).dtype, np.float32)
        self.assertEqual(jets.apply_taylor_to_derivatives((1, 2), np.ones((2, 3), dtype=np.float32)).dtype, np.float32)

    def test_the_dtype_of_the_converters_and_an_integer_array_becomes_the_default_float(self):
        """Each array keeps its floating precision (a probe object's modes each their own); an integer array becomes
        one of the default float."""
        for to_taylor, to_derivatives in KIND_FIRST.values():
            for function in (to_taylor, to_derivatives):
                probe = function.__name__.startswith('probe')
                for given, wanted in ((np.float32, np.float32), (np.float64, np.float64), (np.int64, np.float64)):
                    y = ([np.ones((4, 3, N), dtype=given) for N in SHAPE] if probe
                         else np.ones((4, 3), dtype=given))
                    with self.subTest(function=function.__name__, dtype=np.dtype(given).name):
                        out = function((3,), y)
                        self.assertEqual({a.dtype for a in per_mode('probe' if probe else 'apply', out)},
                                         {np.dtype(wanted)})
                if probe:
                    mixed = function((1, 2), [np.ones((2, 3, 4), dtype=np.float32), np.ones((2, 3, 5))])
                    self.assertEqual((mixed[0].dtype, mixed[1].dtype), (np.float32, np.float64))
''', 'TestDerivativeData: the dtype, the kind row gone, part As dtype test folded')

# ------------------------------------------------- the fold: TestTheKindFirstConverters keeps its refusals only
t = between(t, '''    tensor's outputs by an interpolating polynomial, the factorials slot by slot), and every refusal of theirs with its
    whole message and its named fix run to its end."""
''', '    def test_the_refusals(self):\n', '''    tensor's outputs by an interpolating polynomial, the factorials slot by slot: ``TestDerivativeData``), and every
    refusal of theirs with its whole message and its named fix run to its end."""

''', 'the fold: part As value tests go')
t = sub(t, '''class TestTheKindFirstConverters(unittest.TestCase):
    """The four kind-first converters, ``probe_derivatives_to_taylor``, ``apply_derivatives_to_taylor``,
    ``probe_taylor_to_derivatives`` and ``apply_taylor_to_derivatives``, against oracles of their own (an analytic
    function written out, the mixed partial derivatives of a polynomial by ``polyder``, the derivatives of the dense
''', '''class TestTheKindFirstConverters(unittest.TestCase):
    """The four kind-first converters, ``probe_derivatives_to_taylor``, ``apply_derivatives_to_taylor``,
    ``probe_taylor_to_derivatives`` and ``apply_taylor_to_derivatives`` (their values against oracles of their own: an
    analytic function written out, the mixed partial derivatives of a polynomial by ``polyder``, the derivatives of the
    dense''', 'TestTheKindFirstConverters: the docstring')

t = sub(t, """    dense    tensor's outputs by an interpolating polynomial, the factorials slot by slot: ``TestDerivativeData``), and every
    refusal of theirs with its whole message and its named fix run to its end.\"\"\"
""", """    dense tensor's outputs by an interpolating polynomial, the factorials slot by slot: ``TestDerivativeData``), and
    every refusal of theirs with its whole message and its named fix run to its end.\"\"\"
""", 'TestTheKindFirstConverters: the docstring re-flowed')

# ------------------------------------------------------------------------------------------ TestTheCarriedRefusals (new)
t = sub(t, '''

class TestTheModule(unittest.TestCase):
''', '''

class TestTheCarriedRefusals(unittest.TestCase):
    """K1's functions in ``packing``'s words, and a ``PackedVectors`` refused by every public function of the module
    (``k6/prose_edits.md`` §0, rows C1 to C8): the exception type and the whole message, and each named fix run to its
    end against the call it names (equal values). The probe converters name ``unpack_vectors`` for one packed array
    and a ``PackedVectors``' ``.unpack()``; the apply and entries faces name their probe twin; the functions that take
    both forms (``probe_data_metric``, ``affine_jet``) name both of a ``PackedVectors``' forms."""

    def rows(self):
        rng = np.random.default_rng(40)
        order, F = (2,), (3,)
        y = [rng.standard_normal(F + (7, N)) for N in SHAPE]                       # probe data, F + W + (Ni,)
        ya = rng.standard_normal(F + (7,))                                          # apply data, F + W
        full = [np.ones(F + (1, N)) for N in SHAPE]                                 # a full weight, a W of 1
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        packed, pv = packing.pack_vectors(y), ut3.PackedVectors.pack(y)
        unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)'
        pv_unpack = '; got a PackedVectors (its .unpack() is the ragged form)'
        pv_both = '; got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
        rows = []                                   # (label, call, exception, words, the fix, the call it names)
        # C1: the probe dual-jet converters and the probe preparation, the ragged form only
        for name, what, f in (('probe_jet_to_dual_jet', 'the jet',
                               lambda v: jets.probe_jet_to_dual_jet(order, v, None, None)),
                              ('probe_dual_jet_to_jet', 'the dual jet',
                               lambda v: jets.probe_dual_jet_to_jet(order, v, None, None)),
                              ('prepare_probe_derivative_data', 'y',
                               lambda v: jets.prepare_probe_derivative_data(order, v)),
                              ('prepare_probe_derivative_data', 'validation',
                               lambda v: jets.prepare_probe_derivative_data(order, y, None, v))):
            head = '%s: %s is a tuple or a list of d arrays, one per mode' % (name, what)
            rows += [
                ('C1 %s %s packed' % (name, what), lambda f=f: f(packed), TypeError, head + unpack,
                 lambda f=f: f(packing.unpack_vectors(packed, SHAPE)), lambda f=f: f(y)),
                ('C1 %s %s a PackedVectors' % (name, what), lambda f=f: f(pv), TypeError, head + pv_unpack,
                 lambda f=f: f(pv.unpack()), lambda f=f: f(y)),
            ]
        # C2: the full weight of the probe dual-jet converters
        for name, f in (('probe_jet_to_dual_jet', lambda w: jets.probe_jet_to_dual_jet(order, y, None, w)),
                        ('probe_dual_jet_to_jet', lambda w: jets.probe_dual_jet_to_jet(order, y, None, w))):
            what = 'the jet' if name == 'probe_jet_to_dual_jet' else 'the dual jet'
            head = '%s: the full weight is in the form of %s, a tuple or a list of d = 3 arrays' % (name, what)
            rows += [
                ('C2 %s the full weight packed' % name, lambda f=f: f(packing.pack_vectors(full)), TypeError,
                 head + unpack, lambda f=f: f(packing.unpack_vectors(packing.pack_vectors(full), SHAPE)),
                 lambda f=f: f(full)),
                ('C2 %s the full weight a PackedVectors' % name, lambda f=f: f(ut3.PackedVectors.pack(full)),
                 TypeError, head + pv_unpack, lambda f=f: f(ut3.PackedVectors.pack(full).unpack()),
                 lambda f=f: f(full)),
            ]
        # C3, C4: the probe metric takes both forms; a PackedVectors is told both
        metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)
        rows += [
            ('C3 probe_data_metric r a PackedVectors', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: metric(pv.array), lambda: metric(packed)),
            ('C3 probe_data_metric r a PackedVectors, the ragged fix', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: metric(pv.unpack()), lambda: metric(y)),
            ('C4 probe_data_metric ragged r, the full weight a PackedVectors',
             lambda: metric(y, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays' + pv_unpack,
             lambda: metric(y, ut3.PackedVectors.pack(full).unpack()), lambda: metric(y, full)),
            ('C4 probe_data_metric ragged r, the full weight packed (the words of before)',
             lambda: metric(y, packing.pack_vectors(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays; pack both, or '
             'neither', None, None),
            ('C4 probe_data_metric packed r, the full weight a PackedVectors',
             lambda: metric(packed, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its '
             '.array is the packed array)',
             lambda: metric(packed, ut3.PackedVectors.pack(full).array),
             lambda: metric(packed, packing.pack_vectors(full))),
        ]
        # C5: the apply and entries faces of K1, given probe data (a tuple, a PackedVectors): the probe twin named
        for name, kind, what, f, twin in (
                ('apply_data_metric', 'apply', 'r', lambda v: jets.apply_data_metric(order, v, None, None, None),
                 lambda v: jets.probe_data_metric(order, v, None, None, None)),
                ('entries_data_metric', 'entries', 'r', lambda v: jets.entries_data_metric(v, None, None, None),
                 lambda v: jets.probe_data_metric((), v, None, None, None)),
                ('apply_jet_to_dual_jet', 'apply', 'the jet',
                 lambda v: jets.apply_jet_to_dual_jet(order, v, None, None),
                 lambda v: jets.probe_jet_to_dual_jet(order, v, None, None)),
                ('apply_dual_jet_to_jet', 'apply', 'the dual jet',
                 lambda v: jets.apply_dual_jet_to_jet(order, v, None, None),
                 lambda v: jets.probe_dual_jet_to_jet(order, v, None, None)),
                ('prepare_apply_derivative_data', 'apply', 'y', lambda v: jets.prepare_apply_derivative_data(order, v),
                 lambda v: jets.prepare_probe_derivative_data(order, v))):
            data = y if kind == 'apply' else [a[0] for a in y]                      # entries: no jet axes
            twin_name = name.replace(kind, 'probe', 1) if kind == 'apply' else 'probe_data_metric'
            for label, value, given in (('a tuple', tuple(data), 'tuple'),
                                        ('a PackedVectors', ut3.PackedVectors.pack(data), 'PackedVectors')):
                pv_given = given == 'PackedVectors'
                rows.append(('C5 %s %s %s' % (name, what, label), lambda f=f, v=value: f(v), TypeError,
                             '%s: %s of the %s kind is one array, never a tuple or a list; got a %s (for probe data, '
                             'one array per mode, call %s%s)'
                             % (name, what, kind, given, twin_name, ' on its .unpack()' if pv_given else ''),
                             lambda t=twin, v=value, p=pv_given: t(v.unpack() if p else v),
                             lambda t=twin, v=data: t(v)))
        rows.append(('C5 apply_data_metric the full weight a PackedVectors',
                     lambda: jets.apply_data_metric(order, ya, None, pv, None), TypeError,
                     'apply_data_metric: the full weight of the apply kind is one array, never a tuple or a list; got '
                     'a PackedVectors (for probe data, one array per mode, call probe_data_metric on its .unpack())',
                     None, None))
        # C7: the block weight, one array, refuses a PackedVectors as it refuses a tuple
        blocks = ut3.PackedVectors.pack([np.ones(3)] * 3)
        for name, f, shape in (('probe_data_metric', lambda b: jets.probe_data_metric(order, y, b, None, None),
                                (3, 3)),
                               ('apply_data_metric', lambda b: jets.apply_data_metric(order, ya, b, None, None), (3,)),
                               ('prepare_apply_derivative_data',
                                lambda b: jets.prepare_apply_derivative_data(order, ya, b), (3,))):
            rows.append(('C7 %s the block weight a PackedVectors' % name, lambda f=f: f(blocks), TypeError,
                         '%s: the block weight is one array of the block shape %s (a number for entries), the same on '
                         'both layouts, never a tuple or a list; got a PackedVectors' % (name, shape), None, None))
        rows.append(('C7 derivative_block_weight_to_taylor a PackedVectors',
                     lambda: jets.derivative_block_weight_to_taylor(order, blocks), TypeError,
                     'derivative_block_weight_to_taylor: it converts a block weight chosen for derivative residuals, '
                     'one array, (d,)+F or F; got a PackedVectors (with no weight, prepare_probe_derivative_data and '
                     'prepare_apply_derivative_data return the k! table)',
                     lambda: jets.prepare_apply_derivative_data(order, ya)[1], lambda: factorials(order)))
        # C8: affine_jet takes both forms; a PackedVectors, in either place, is told both
        pw = ut3.PackedVectors.pack(ww)
        rows += [
            ('C8 affine_jet ww a PackedVectors', lambda: jets.affine_jet(pw, ww), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: jets.affine_jet(pw.unpack(), ww), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet a direction a PackedVectors', lambda: jets.affine_jet(ww, pw), TypeError,
             'affine_jet: direction 0 is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: jets.affine_jet(ww, pw.unpack()), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet no direction, ww a PackedVectors', lambda: jets.affine_jet(pw), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: jets.affine_jet(pw.array), lambda: jets.affine_jet(packing.pack_vectors(ww))),
        ]
        return rows

    def test_every_refusal_with_its_words_and_its_fix(self):
        for label, call, error, words, fix, reference in self.rows():
            with self.subTest(row=label):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    call()
                if fix is not None:
                    self.assertTrue(same_values(fix(), reference()))


class TestTheModule(unittest.TestCase):
''', 'TestTheCarriedRefusals')

t = sub(t, '''    def test_every_public_function_has_a_doctest(self):
        for name in jets.__all__:
''', '''    def test_the_kind_switched_helpers_are_gone(self):
        """The kind is in the name of every function that depends on it: the five kind-switched helpers of earlier
        builds (two converters here, three in ``data_preparation``, all re-exported by ``t3toolbox.fitting``) are in
        no module, nor are the private helpers that read a ``kind``; the four converters are in ``__all__``."""
        import t3toolbox.backend.data_preparation as data_preparation
        for name in ('probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
                     'apply_taylor_to_derivatives'):
            self.assertIn(name, jets.__all__)
        for module in (jets, data_preparation, fitting):
            for name in ('derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction',
                         'rescale_coordinates'):
                with self.subTest(module=module.__name__, name=name):
                    self.assertNotIn(name, module.__all__)
                    self.assertFalse(hasattr(module, name))
        for name in ('_require_kind', '_kind_and_order', '_KINDS', '_arrays', '_of_type_of_z', '_scale_slots'):
            with self.subTest(module='t3toolbox.backend.jets', name=name):
                self.assertFalse(hasattr(jets, name))

    def test_every_public_function_has_a_doctest(self):
        for name in jets.__all__:
''', 'TestTheModule: the kind-switched helpers are gone')

# --------------------------------------------------------------------------------------------------- TestFrontendReach
t = between(t, '''    def test_the_names_of_t3toolbox_fitting(self):
''', '''        for name in ('probe_jet_to_dual_jet', 'apply_jet_to_dual_jet', 'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet',
''', '''    def test_the_names_of_t3toolbox_fitting(self):
        """The preparation functions and the jet helpers whose names carry no kind are reachable from
        ``t3toolbox.fitting`` under their backend names, the backend functions themselves (the kind-first ones are the
        next test's). The checkers are not re-exported, and neither are the dual-jet converters: the engine's turned
        form is the backend's (M1, 9.2), so no frontend name takes or returns it. Nor are the kind-switched helpers of
        earlier builds, which are gone."""
        import t3toolbox.backend.data_preparation as data_preparation
        from_jets = ('affine_jet', 'index_to_one_hot', 'derivative_block_weight_to_taylor',
                     'prepare_probe_derivative_data', 'prepare_apply_derivative_data', 'probe_data_metric',
                     'apply_data_metric', 'entries_data_metric')
        from_preparation = ('equalizing_weight', 't3_unscale_coordinates')
        for module, names in ((jets, from_jets), (data_preparation, from_preparation)):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(fitting, name), getattr(module, name))
                    self.assertIn(name, fitting.__all__)
''', 'TestFrontendReach: the names of fitting')
t = sub(t, '''                     'data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight',    # the one-weight functions, gone
                     'prepare_derivative_data'):
''', '''                     'data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight',    # the one-weight functions, gone
                     'prepare_derivative_data',
                     'derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction',
                     'rescale_coordinates'):                                         # the kind-switched ones, gone
''', 'TestFrontendReach: the kind-switched names are not in fitting')
F[P] = t
F.write()
