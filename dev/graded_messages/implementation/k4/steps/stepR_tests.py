"""K4 part R, step R_tests: the 10 nodes part T left for part R (``k4/partT_LEFT_FOR_PART_R.txt``), and adam's test
(prose §6). Each converted node keeps its subject in the new rule's terms, or is replaced (said below); the words
asserted are prose §0's, and the engine's where a malformation survives packing (the M3 rule).

- ``test_frontend_sampling::test_the_uniform_classes``: its case labelled ``ragged`` (part T restored it as the old
  form) becomes U1's row for probe and apply; the packed case and the entries index unchanged.
- ``test_frontend_sampling::test_a_malformed_sample_raises``: the uniform rows meet the container first (U1, I1); the
  malformations that survive packing (too few jet axes; an index of ``d - 1`` rows or a float dtype) reach the engine,
  asserted in its words.
- ``::test_entries_takes_no_order_and_converts_a_nested_list``: the ragged pairs stay; the uniform calls with a nested
  list become I1 rows (the uniform pairs of array calls stay as the agreement of the methods with each other).
- ``test_data_preparation::test_the_methods_raise_on_scales_of_the_wrong_form``: the ragged rows stay; the uniform
  rows become U1, U2, U4, U5, U6.
- ``backend/test_uniform_fitting::TestUniformSamplingMirror``: replaced by ``TestUniformSamplingTakesPackedVectors``
  (three tests, renamed: the subject is no longer a mirror), the new law against the ragged layer, the old forms U1,
  U2 rows.
- ``test_ragged_sequences::test_the_frontend_takes_either_form``: renamed ``test_the_frontend_takes_one_array``; the
  tuple and list rows I1; ``()`` I1; a 0-d array the engine's ``ValueError`` (its shape; it was the ragged checker's
  ``TypeError`` before). ``::test_a_dtype_that_is_not_an_integer_one_is_refused``: the frontend subtest a frontend
  packed batch refused at entry in ``unpack_index``'s words (its label says so).
- ``test_optimizers_frontend``: ``test_the_batch_is_checked_unless_packed_for_a_uniform_point`` replaced by
  ``test_the_batch_is_checked_where_it_enters`` (build notes R-D4); ``_NoDrawBatch`` a type of its own (it delegates
  to a backend batch and has no ``take`` or ``n_measurements``); adam's warning matched by its words;
  ``test_frame_on_a_corewise_geometry_raises_structurally`` gives the uniform point a packed batch (it met E2's order
  only by luck: ``frame=`` is checked first).
- ``oracle_sweeps/sweep_models.py``: a uniform probe model's ``jacobian`` is a ``PackedVectors``; the sweep reads its
  ``.array`` (its own padding check kept). The coordinator's additions to the left list (2026-12-03).

    python3 -B stepR_tests.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ================================================================ test_frontend_sampling.py
P = 'tests/test_frontend_sampling.py'
t = F[P]
assert 'got a (list|tuple)' not in t, 'built already'
t = sub(t, """        \"\"\"Against the ragged methods on the real parts, with a ragged and a packed sample (probe mirrors).\"\"\"
""", """        \"\"\"Against the ragged methods on the real parts: the packed sample as a ``PackedVectors`` (probe returns
        one); the ragged sample of probe and apply refused by the uniform methods (U1, naming the fix).\"\"\"
""", "test_the_uniform_classes' docstring")
t = sub(t, """                            ref = getattr(x, kind + name)(tuple(s), *([y.data] if args else []), **kw)
                            got = getattr(xu, kind + name)(su, *([yu.data[:2]] if args else []), **kw)
                            if kind == 'probe' and form == 'packed':
                                self.assertIsInstance(got, ut3.PackedVectors)
                                got = got.unpack()
                            elif kind == 'probe':
                                self.assertIsInstance(got, tuple)
                            self.assertLess(relerr(got, ref), 1e-12)
""", """                            ref = getattr(x, kind + name)(tuple(s), *([y.data] if args else []), **kw)
                            call = lambda: getattr(xu, kind + name)(su, *([yu.data[:2]] if args else []), **kw)
                            if kind != 'entries' and form == 'ragged':        # the old form: refused (U1)
                                with self.assertRaisesRegex(TypeError, r'ww is a PackedVectors, .*; got a (list|tuple) '
                                                                       r'\\(ragged\\); pack it once with '
                                                                       r'PackedVectors\\.pack\\(ww, N=6'):
                                    call()
                                continue
                            got = call()
                            if kind == 'probe':
                                self.assertIsInstance(got, ut3.PackedVectors)
                                got = got.unpack()
                            self.assertLess(relerr(got, ref), 1e-12)
""", "test_the_uniform_classes: the ragged case is U1's row (part T restored it as the old form)")
t = sub(t, '''    def test_a_malformed_sample_raises(self):
        for kind in ('probe', 'apply'):
            good = sample_of(kind, self.rng)
            bad = {
                'd - 1 modes': good[:2],
                'a mismatched W': [good[0], good[1][:2], good[2]],
                'too few axes for the jet shape': good,           # with order (1, 1): two jet axes, W, the mode
            }
            for label, s in bad.items():
                order = (1, 1) if label.startswith('too few') else ()
                for name, call in self.methods(kind, order).items():
                    with self.subTest(case=label, method=name):
                        with self.assertRaises(ValueError):
                            call(s)
        idx = sample_of('entries', self.rng)
        for label, s in {'d - 1 rows': idx[:2], 'a float index': idx.astype(float)}.items():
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
''', '''    def test_a_malformed_sample_raises(self):
        """A malformed sample is refused by every method. The ragged methods refuse a malformed ragged sample with a
        ``ValueError``. The uniform methods take one form (a ``PackedVectors``; an index, one array), so a ragged
        sample meets its container first (a ``TypeError`` naming the fix), and a malformation that survives packing
        reaches the engine (its words)."""
        for kind in ('probe', 'apply'):
            good = sample_of(kind, self.rng)
            bad = {
                'd - 1 modes': good[:2],
                'a mismatched W': [good[0], good[1][:2], good[2]],
                'too few axes for the jet shape': good,           # with order (1, 1): two jet axes, W, the mode
            }
            for label, s in bad.items():
                order = (1, 1) if label.startswith('too few') else ()
                for name, call in self.methods(kind, order).items():
                    with self.subTest(case=label, method=name):
                        if name.startswith('UT3'):                  # the container first
                            with self.assertRaisesRegex(TypeError, r'ww is a PackedVectors, .*; got a (list|tuple) '
                                                                   r'\\(ragged\\); pack it once'):
                                call(s)
                        else:
                            with self.assertRaises(ValueError):
                                call(s)
            packed = ut3.PackedVectors.pack(good, N=self.xu.N)       # survives packing: too few axes for (1, 1)
            for name, call in self.methods(kind, (1, 1)).items():
                if name.startswith('UT3'):
                    with self.subTest(case='packed, too few axes for the jet shape', method=name):
                        with self.assertRaisesRegex(ValueError, '^sampling_variables: every input must have the '
                                                                'sample stack W'):
                            call(packed)
        idx = sample_of('entries', self.rng)
        engine = {'d - 1 rows': "^sampling_variables: the entries kind's index has one row per mode",
                  'a float index': '^sampling_variables: the entries index must be an integer array; got dtype'}
        for label, s in {'d - 1 rows': idx[:2], 'a float index': idx.astype(float)}.items():
            for name, call in self.methods('entries').items():
                with self.subTest(case=label, method=name):
                    if name.startswith(('TT.', 'T3Tangent.')):      # ragged: one array refused, then the row's rule
                        with self.assertRaises(TypeError):
                            call(s)
                        with self.assertRaises(ValueError):
                            call(tuple(s))
                    else:                                           # uniform: the tuple refused, the array the engine's
                        with self.assertRaisesRegex(TypeError, r'index is one integer array of shape \\(d,\\)\\+W on '
                                                               r'the uniform layer; got a tuple \\(ragged\\)'):
                            call(tuple(s))
                        with self.assertRaisesRegex(ValueError, engine[label]):
                            call(s)
''', 'test_a_malformed_sample_raises')
t = sub(t, '''        pairs = [
            (self.x.entries(as_list), self.x.entries(tuple(idx))),
            (self.xu.entries(as_list), self.xu.entries(idx)),
            (self.v.entries(as_list), self.v.entries(tuple(idx))),
            (self.vu.entries(as_list), self.vu.entries(idx)),
''', '''        uniform = {                                     # the uniform layer takes one array: a nested list is I1
            'UT3.entries': lambda i: self.xu.entries(i),
            'UT3Tangent.entries': lambda i: self.vu.entries(i),
            'UT3Tangent.entries_transpose': lambda i: ut3m.UT3Tangent.entries_transpose(self.vu.frame, i, c=c),
            'UT3.entries_corewise_transpose': lambda i: self.xu.entries_corewise_transpose(i, c=c),
            'UT3.entries_corewise_tangent': lambda i: self.xu.entries_corewise_tangent(i, self.yu.data[:2]),
            'UT3.entries_corewise_hessian': lambda i: self.xu.entries_corewise_hessian(i, c, self.yu.data[:2]),
        }
        for name, call in uniform.items():
            with self.subTest(method=name, index='a nested list'):
                with self.assertRaisesRegex(TypeError, r'index is one integer array of shape \\(d,\\)\\+W on the uniform '
                                                       r'layer; got a list \\(ragged\\)'):
                    call(as_list)
        pairs = [
            (self.x.entries(as_list), self.x.entries(tuple(idx))),
            (self.v.entries(as_list), self.v.entries(tuple(idx))),
''', 'the nested list on the uniform layer: I1')
for old, new in ((
        '''            (ut3m.UT3Tangent.entries_transpose(self.vu.frame, as_list, c=c).variations.supercores,
             ut3m.UT3Tangent.entries_transpose(self.vu.frame, idx, c=c).variations.supercores),
            (self.xu.entries_corewise_transpose(as_list, c=c), self.xu.entries_corewise_transpose(idx, c=c)),
            (self.xu.entries_corewise_tangent(as_list, self.yu.data[:2]),
             self.xu.entries_corewise_tangent(idx, self.yu.data[:2])),
            (self.xu.entries_corewise_hessian(as_list, c, self.yu.data[:2]),
             self.xu.entries_corewise_hessian(idx, c, self.yu.data[:2])),
        ]
''', '''        ]
'''),):
    t = sub(t, old, new, 'the uniform list pairs: now I1 rows')
F[P] = t

# ================================================================ test_data_preparation.py
P = 'tests/test_data_preparation.py'
F[P] = sub(F[P], '''    def test_the_methods_raise_on_scales_of_the_wrong_form(self):
        """Structural, so always an error, on both classes, through the backend checker: one vector of ``Ni``
        scales per mode (O-35)."""
        s = self.scales
        for x in (self.x, ut3.UniformTuckerTensorTrain.from_t3(self.x)):
            with self.subTest(layout=type(x).__name__):
                for bad, pattern in self.wrong_scales():
                    with self.assertRaisesRegex(ValueError, pattern):
                        x.unscale_coordinates(bad)
                self.assertIsNotNone(x.unscale_coordinates(tuple(s)))
                with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
                    with self.assertRaisesRegex(ValueError, 'the checker'):     # the method calls the backend checker
                        x.unscale_coordinates(s)
''', '''    def test_the_methods_raise_on_scales_of_the_wrong_form(self):
        """Structural, so always an error. The ragged method checks its ragged scales through the backend checker:
        one vector of ``Ni`` scales per mode (O-35). The uniform method takes a ``PackedVectors`` of the tensor's
        mode sizes and ``N``, of shape ``(d, N)``, and refuses anything else in its own words."""
        s = self.scales
        x = self.x
        with self.subTest(layout='TuckerTensorTrain'):
            for bad, pattern in self.wrong_scales():
                with self.assertRaisesRegex(ValueError, pattern):
                    x.unscale_coordinates(bad)
            self.assertIsNotNone(x.unscale_coordinates(tuple(s)))
            with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
                with self.assertRaisesRegex(ValueError, 'the checker'):     # the method calls the backend checker
                    x.unscale_coordinates(s)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        who, N = 'UniformTuckerTensorTrain.unscale_coordinates', ux.N
        head = who + ': scales is a PackedVectors, the packed array with the mode sizes it was packed from; got '
        other = [np.ones(n) for n in x.shape[:-1]] + [np.ones(x.shape[-1] - 1)]
        rows = [('U1', TypeError, head + 'a list (ragged); pack it once with PackedVectors.pack(scales, N=%d)' % N,
                 list(s)),
                ('U2', TypeError, head + 'one bare array; wrap a packed array with its mode sizes, '
                 'PackedVectors(array, %s)' % (tuple(x.shape),), ut3.PackedVectors.pack(s).array),
                ('U4', ValueError, '%s: scales has the mode sizes %s, where this tensor has the shape %s; data of '
                 'other widths are not data of this tensor' % (who, tuple(x.shape[:-1]) + (x.shape[-1] - 1,),
                                                               tuple(x.shape)),
                 ut3.PackedVectors.pack(other, N=N)),
                ('U5', ValueError, '%s: scales is packed to N = %d, where this tensor is padded to N = %d; repack it '
                 'with PackedVectors.pack(scales.unpack(), N=%d)' % (who, N + 2, N, N),
                 ut3.PackedVectors.pack(s, N=N + 2)),
                ('U6', ValueError, '%s: scales has shape %s; one scale per coordinate, packed (d, N)'
                 % (who, (len(x.shape), 2, N)), ut3.PackedVectors(np.ones((len(x.shape), 2, N)), tuple(x.shape)))]
        for row, error, words, bad in rows:
            with self.subTest(layout='UniformTuckerTensorTrain', row=row):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    ux.unscale_coordinates(bad)
        self.assertTrue(np.allclose(ux.unscale_coordinates(ut3.PackedVectors.pack(s, N=N)).to_dense(),
                                    x.unscale_coordinates(s).to_dense()))
''', 'test_the_methods_raise_on_scales_of_the_wrong_form')
if '\nimport re\n' not in F[P]:
    F[P] = sub(F[P], 'import math\nimport unittest\n', 'import math\nimport re\nimport unittest\n', 'import re')

# ================================================================ backend/test_uniform_fitting.py
P = 'tests/backend/test_uniform_fitting.py'
t = F[P]
a = t.index('class TestUniformSamplingMirror(unittest.TestCase):')
b = t.index('class TestUniformProblem(unittest.TestCase):')
t = t[:a] + '''class TestUniformSamplingTakesPackedVectors(unittest.TestCase):
    """The uniform frontend's sampling methods take a ``PackedVectors`` (the packed array with its mode sizes); probe
    returns one of the tensor's mode sizes; each agrees, unpacked, with the ragged layer on the ragged operands. The two
    forms 2026.5.0 took (a ragged sequence, one bare packed array) are refused with a ``TypeError`` naming the fix."""
    def setUp(self):
        np.random.seed(0)
        self.x = _uniform_x(0)
        self.N = self.x.data[0].shape[-1]

    def _ww(self, W=6):
        return [np.random.randn(W, n) for n in _STRUCT[0]]

    def _refused(self, call, ww_r, ww_p, who):
        head = '^' + re.escape(who + ': ww is a PackedVectors, the packed array with the mode sizes it was packed '
                                     'from; got ')
        with self.assertRaisesRegex(TypeError, head + re.escape('a list (ragged); pack it once with '
                                                                'PackedVectors.pack(ww, N=%d)' % self.N)):
            call(ww_r)
        bare = 'one bare array; wrap a packed array with its mode sizes, PackedVectors(array, %s)' % (
            tuple(_STRUCT[0]),)
        with self.assertRaisesRegex(TypeError, head + re.escape(bare)):
            call(ww_p)

    def test_probe_takes_packed_vectors_and_agrees(self):
        ww_r = self._ww()
        out = self.x.probe(ut3.PackedVectors.pack(ww_r, N=self.N))
        self.assertIsInstance(out, ut3.PackedVectors)
        self.assertEqual(out.mode_sizes, tuple(_STRUCT[0]))
        self.assertTrue(all(np.allclose(a, b) for a, b in zip(out.unpack(), self.x.to_t3().probe(ww_r))))
        self._refused(self.x.probe, ww_r, uops.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.probe')

    def test_apply_takes_packed_vectors(self):
        ww_r = self._ww()
        self.assertTrue(np.allclose(self.x.apply(ut3.PackedVectors.pack(ww_r, N=self.N)), self.x.to_t3().apply(ww_r)))
        self._refused(self.x.apply, ww_r, uops.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.apply')

    def test_probe_derivatives_take_packed_vectors_and_agree(self):
        ww_r, pp_r = self._ww(), self._ww()
        out = dd.forward(self.x, 'probe', ww_r, pp_r, 3)              # the harness packs a ragged jet for a uniform x
        ref = dd.forward(self.x.to_t3(), 'probe', ww_r, pp_r, 3)
        self.assertTrue(all(np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(out, ref)))
        with self.assertRaisesRegex(TypeError, r'ww is a PackedVectors, .*; got one bare array'):
            dd.forward(self.x, 'probe', uops.pack_vectors(ww_r, self.N), uops.pack_vectors(pp_r, self.N), 3)


''' + t[b:]
if '\nimport re\n' not in t:
    t = sub(t, 'import unittest\n', 'import re\nimport unittest\n', 'import re')
if 'uniform_tucker_tensor_train as ut3' not in t:
    t = sub(t, 'import numpy as np\n', 'import numpy as np\n\nimport t3toolbox.uniform_tucker_tensor_train as ut3\n',
            'import ut3')
F[P] = t

# ================================================================ test_ragged_sequences.py
P = 'tests/test_ragged_sequences.py'
t = F[P]
t = sub(t, """    '''The uniform frontend takes the index in either form until it takes the packed one only; the uniform engine
    reads it as one array and refuses a dtype that is not an integer one (a bool included), eagerly and under jit,
    and through a uniform entries fit whose packed batch the frontend does not check.'''
""", """    '''The uniform frontend takes the index packed, one array; the uniform engine reads it as one array and refuses a
    dtype that is not an integer one (a bool included), eagerly and under jit; a uniform entries fit refuses it where
    its packed batch enters, before any work.'''
""", 'the class docstring')
t = sub(t, '''    def test_the_frontend_takes_either_form(self):
        for form, index in (('a tuple', self.idx), ('a list of lists', [m.tolist() for m in self.idx]),
                            ('one array (d,)+W', np.stack(self.idx))):
            with self.subTest(form=form):
                np.testing.assert_allclose(self.ux.entries(index), self.X[self.idx], rtol=1e-10)
        with self.assertRaises(ValueError):
            self.ux.entries(())
        with self.assertRaises(TypeError):
            self.ux.entries(np.array(3))
''', '''    def test_the_frontend_takes_one_array(self):
        np.testing.assert_allclose(self.ux.entries(np.stack(self.idx)), self.X[self.idx], rtol=1e-10)
        head = (r"^UniformTuckerTensorTrain\\.entries: index is one integer array of shape \\(d,\\)\\+W on the uniform "
                r"layer; got ")
        for form, index, given in (('a tuple', self.idx, 'a tuple'), ('a list of lists', [m.tolist() for m in self.idx],
                                                                       'a list'), ('()', (), 'a tuple')):
            with self.subTest(form=form):
                with self.assertRaisesRegex(TypeError, head + given + r" \\(ragged\\); pack numpy's multi-index"):
                    self.ux.entries(index)
        with self.assertRaisesRegex(ValueError, "^sampling_variables: the entries kind's index has one row per mode"):
            self.ux.entries(np.array(3))
''', 'test_the_frontend_takes_either_form -> one array')
t = sub(t, '''            with self.subTest(dtype=label, path='newton_cg, a packed batch (not checked by the frontend)'):
                with self.assertRaisesRegex(ValueError, words):
                    topt.newton_cg(ut3m.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch, self.ux, max_newton=1)
''', '''            with self.subTest(dtype=label, path='newton_cg, a packed batch (checked where it enters)'):
                with self.assertRaisesRegex(ValueError, '^unpack_index: index must be an integer array; got dtype'):
                    topt.newton_cg(ut3m.UNIFORM_MANIFOLD, LeastSquaresOracle(),
                                   fitting.LeastSquaresBatch('entries', (), index, np.zeros(7)), self.ux, max_newton=1)
''', 'the dtype test: the frontend batch checked at entry')
F[P] = t

# ================================================================ test_optimizers_frontend.py
P = 'tests/test_optimizers_frontend.py'
t = F[P]
a = t.index('    def test_the_batch_is_checked_unless_packed_for_a_uniform_point(self):')
b = t.index('    def test_the_old_plain_probe_weight_of_length_one_broadcasts(self):')
t = t[:a] + '''    def test_the_batch_is_checked_where_it_enters(self):
        """``prepare_batch`` takes the frontend batch in the point's form, compares a packed one with the point and
        checks it whole before any work (a packed one on its members unpacked with its mode sizes), unless
        ``check=False`` (a draw's batch); it hands the backend the batch's ``.data``. The backend batch is refused (E1),
        and so is a ragged batch on a uniform point (E2)."""
        from unittest import mock
        import t3toolbox.fitting as fitting
        import t3toolbox.backend.fitting as bfit
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        packed = self.batch.pack(N=ux.N)
        for x, batch in ((self.x, self.batch), (ux, packed)):
            for check in (True, False):
                with self.subTest(layer=type(x).__name__, check=check):
                    with mock.patch.object(fitting.LeastSquaresBatch, 'check') as checker:
                        out = fitting.prepare_batch(batch, x, 'newton_cg', check=check)
                    self.assertEqual(checker.called, check)
                    self.assertIs(type(out), bfit.LeastSquaresBatch)
                    self.assertEqual(isinstance(out.sample, (tuple, list)), x is self.x)
        for x, backend_batch in ((self.x, self.batch.data), (ux, packed.data)):
            with self.subTest(refused='E1', layer=type(x).__name__):
                with self.assertRaisesRegex(TypeError, r"^newton_cg: the batch is a t3toolbox\\.backend\\.fitting\\."
                                                       r"LeastSquaresBatch, the backend's; the frontend takes"):
                    fitting.prepare_batch(backend_batch, x, 'newton_cg')
        with self.subTest(refused='E2'):
            with self.assertRaisesRegex(TypeError, r'^newton_cg: a UniformTuckerTensorTrain takes a packed batch; the '
                                                   r'batch is ragged: pack it once with batch\\.pack\\(N=%d\\)$' % ux.N):
                fitting.prepare_batch(self.batch, ux, 'newton_cg')

''' + t[b:]
t = sub(t, '''def _batch_subclass(name, **fields):
    import dataclasses as dc_
    from t3toolbox.backend.fitting import LeastSquaresBatch                     # a user's own batch type
    return dc_.dataclass(frozen=True, eq=False, init=False)(type(name, (LeastSquaresBatch,), fields))


_NoDrawBatch = _batch_subclass('_NoDrawBatch', take=None, n_measurements=None)
''', '''class _NoDrawBatch:
    \'\'\'A user's own batch type, a subclass of neither library batch (the frontend refuses the backend's and its
    subclasses): it holds a backend batch and reads its fields from it, and has no ``take`` or ``n_measurements``, so
    the default draw cannot use it.\'\'\'

    def __init__(self, kind, order, sample, y):
        from t3toolbox.backend.fitting import LeastSquaresBatch
        self._batch = LeastSquaresBatch(kind, order, sample, y)

    def __getattr__(self, name):
        if name in ('take', 'n_measurements', '_batch'):
            raise AttributeError(name)
        return getattr(self._batch, name)
''', '_NoDrawBatch, a type of its own')
t = sub(t, '''        # and adam-on-manifold warns (gauge-dependent moments).
''', '''        # and adam on a manifold geometry warns that it is ill-advised and unsupported (gauge-dependent moments).
''', "adam's comment (prose §6)")
t = sub(t, '''        with self.assertWarns(RuntimeWarning):
            x_opt, stats = topt.adam(t3m.MANIFOLD, 'apply', self.ww, self.b, x0, np.random.default_rng(0),
''', '''        with self.assertWarnsRegex(RuntimeWarning, 'ill-advised and unsupported'):
            x_opt, stats = topt.adam(t3m.MANIFOLD, 'apply', self.ww, self.b, x0, np.random.default_rng(0),
''', "adam's warning (prose §6)")
t = sub(t, """        frame = geometry.frame(x)
                for unsafe in (False, True):
                    with self.assertRaisesRegex(ValueError, 'frame= needs a manifold geometry'):
                        if unsafe:
                            with safety.unsafe():
                                fitting.local_model(geometry, self.oracle, self.batch, x, frame=frame)
                        else:
                            fitting.local_model(geometry, self.oracle, self.batch, x, frame=frame)
""", """        frame = geometry.frame(x)
                batch = self.batch.pack(N=x.N) if x is ux else self.batch     # the batch in the point's form
                for unsafe in (False, True):
                    with self.assertRaisesRegex(ValueError, 'frame= needs a manifold geometry'):
                        if unsafe:
                            with safety.unsafe():
                                fitting.local_model(geometry, self.oracle, batch, x, frame=frame)
                        else:
                            fitting.local_model(geometry, self.oracle, batch, x, frame=frame)
""", 'test_frame_on_a_corewise_geometry_raises_structurally: a packed batch on the uniform point')
F[P] = t

# ================================================================ oracle_sweeps/sweep_models.py
P = 'tests/oracle_sweeps/sweep_models.py'
F[P] = sub(F[P], """    if kind.startswith('probe') and not isinstance(Jp_lib, (list, tuple)):   # uniform: packed (d,)+[o]+W+(N,)
        Jp_lib = np.asarray(Jp_lib)
""", """    if kind.startswith('probe') and not isinstance(Jp_lib, (list, tuple)):   # uniform: a PackedVectors
        Jp_lib = np.asarray(Jp_lib.array)                                         #   (d,)+[o]+W+(N,)
""", "the sweep reads a uniform probe model's J p as a PackedVectors")
F.write()
