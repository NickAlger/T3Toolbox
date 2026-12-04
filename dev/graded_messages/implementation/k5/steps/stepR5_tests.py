"""K5 part R, step 5: the tests (K5_DESIGN_NOTE.md §5.1 items 7, 9, 10; §5.2's part R; part T's list of the nodes left
for R, k5/partT_LEFT_FOR_PARTS_S_AND_R.txt, each converted or replaced as it says).

- ``tests/test_ragged_sequences.py``: ``TestTheUniformBackend`` (new: the refusal table, the twins, the released
  rows, ``frame_padded_width``); the table's two engine rows to D5's words; the packed index's ``pack_batch`` line
  to B1.
- ``tests/test_sampling_uniform.py``: the engine's E1 (in place of its packing); the ``pack_if_ragged`` line deleted;
  E11's words.
- ``tests/test_engine_data_space.py``: ``TestTheUniformEdgeOfOne``'s rows that hand the uniform engine a ragged
  ``y`` or full weight: a list is E3 / E4 (a ``TypeError``); mixed edges and modes of different size-1 axes, ragged
  only (one packed array cannot hold them); the 'ragged in' row gone.
- ``tests/test_sampling_functions.py``: E12's words on the uniform rows; the twins' ragged-sample rows replaced by
  ``TestTheUniformBackend``'s E1 and E2 rows (the twins' test keeps their packed rows).
- ``tests/test_oracle_data_space.py``: a packed batch refused (B1); the oracle's ragged ``y`` on a uniform frame (O1).
- ``tests/backend/test_uniform_fitting.py``: ``pack_sample``'s rows deleted; ``pack_batch``'s rows (item 9).
- ``tests/test_frontend_sampling.py``: E14's words. ``tests/test_sampling_graph.py``, ``tests/test_sampling_apply.py``:
  E6 (a ``TypeError``). ``tests/test_packing.py``: the re-exports gone; a backend user's walk (item 7).
  ``tests/test_import_graph.py``: ``data_preparation``'s set; the four modules do not import ``ut3_operations``.
- ``tests/test_packed_frontend.py``: the row U6 meets the backend's S3 (the part R closer).

    python3 -B stepR5_tests.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'

# ------------------------------------------------------------------------------------------------ test_ragged_sequences
RS = 'tests/test_ragged_sequences.py'
t = F[RS]
t = sub(t, '''import inspect
import itertools
''', '''import dataclasses as dc
import inspect
import itertools
''', 'rs: import dataclasses')
t = sub(t, '''import t3toolbox.uniform_manifold as ut3m
''', '''import t3toolbox.uniform_manifold as ut3m
import t3toolbox.uniform_frame_variations_format as ufv
''', 'rs: import ufv')
t = sub(t, "         TypeError, 'sampling_variables: y of the apply kind is one array, of the type of z'),\n",
        "         TypeError, 'the data y of the apply kind is one array, of the type of z'),\n", 'rs: D5, apply')
t = sub(t, "         TypeError, 'sampling_variables: y of the entries kind is one array, of the type of z'),\n",
        "         TypeError, 'the data y of the entries kind is one array, of the type of z'),\n", 'rs: D5, entries')
t = sub(t, '''                    self.assertIs(pack_batch(packed).sample, packed.sample)          # a packed index is kept
''', '''                    with self.assertRaisesRegex(TypeError, 'pack_batch: packs a ragged batch, once'):
                        pack_batch(packed)                                      # a packed index: packed once
''', 'rs: B1 for a packed index')
t = sub(t, '''

if __name__ == '__main__':
''', '''

''' + (NEW / 'partR_uniform_backend.py.txt').read_text().rstrip('\n') + '''


if __name__ == '__main__':
''', 'rs: TestTheUniformBackend')
F[RS] = t

# ------------------------------------------------------------------------------------------------ test_sampling_uniform
SU = 'tests/test_sampling_uniform.py'
t = F[SU]
t = sub(t, '''    def test_a_ragged_sample_is_packed_by_the_engine(self):
        """A uniform call given the ragged input jets of modes of different jet sizes packs them itself (zero
        coefficients on the jet axes, zero mode padding): the same as the call given them packed."""
        case = UniformCase('probe', (2,), (), True, False, (1, 2), ((3, 2), (1, 1), (2, 3)), '_corewise', seed=9)
        names = ('z', 'g', 'xi')
        packed = np.asarray(packing.pack_vectors(case.ragged_sample, case.Np, len_P=2))
        given_packed = sv.sampling_variables('probe', case.frame, packed, names, **case.arguments())
        given_ragged = sv.sampling_variables('probe', case.frame, case.ragged_sample, names, **case.arguments())
        for a, b in zip(defs_arrays(given_ragged), defs_arrays(given_packed)):
            self.assertTrue(np.array_equal(a, b))
''', '''    def test_a_ragged_sample_is_refused_naming_the_packer(self):
        """A uniform call given the ragged input jets of modes of different jet sizes is refused (the engine converts
        no form), naming the packer with the frame's width and the jet shape; that packer, run, gives per element the
        ragged engine's values (zero coefficients on the jet axes, zero mode padding)."""
        case = UniformCase('probe', (2,), (), True, False, (1, 2), ((3, 2), (1, 1), (2, 3)), '_corewise', seed=9)
        names = ('z', 'g', 'xi')
        with self.assertRaisesRegex(TypeError, r'^sampling_variables: on a uniform frame the input jets are one packed '
                                               r'array, \\(d,\\)\\+F_in\\+W\\+\\(N,\\); got a list \\(ragged\\); pack them '
                                               r'once with packing\\.pack_vectors\\(ww, N=%d, len_P=2\\)$' % case.Np):
            sv.sampling_variables('probe', case.frame, list(case.ragged_sample), names, **case.arguments())
        packed = packing.pack_vectors(case.ragged_sample, N=case.Np, len_P=2)                       # the fix, run
        got = sv.sampling_variables('probe', case.frame, packed, names, **case.arguments())
        for name, value in zip(names, got):
            want = {(k, c): sv.sampling_variables('probe', case.ragged_frame(c), case.ragged_sample, (name,),
                                                  **case.ragged_arguments(k, c))[0]
                    for k in case.directions_k for c in case.elements}
            compare(self, case, name, value, want)
''', 'su: E1 in place of the engine packing')
t = sub(t, '''        self.assertIs(ut3_operations.pack_if_ragged(packed, len_P=2), packed)
''', '', 'su: the pack_if_ragged line')
t = sub(t, '''        with self.assertRaisesRegex(ValueError, r'U\\[0\\] has shape'):
''', '''        with self.assertRaisesRegex(ValueError, r"every supercore must have the frame's d and its stack C, read off "
                                                r'D: U has shape'):
''', "su: E11's words")
F[SU] = t

# ---------------------------------------------------------------------------------------------- test_engine_data_space
ED = 'tests/test_engine_data_space.py'
t = F[ED]
t = sub(t, '''    stack axes disagree (the refusal names ``np.broadcast_to``, and comes before any packing); what stays is the
''', '''    stack axes disagree (the refusal names ``np.broadcast_to``); the uniform layout takes them packed only; what
    stays is the
''', 'ed: class docstring')
t = sub(t, '''        """Every mode's edge 1, given ragged or packed, for ``y`` or the full weight: refused on both layouts (M2's
        edge-of-1 form; since K1's part 2 written out on the edge, ``np.broadcast_to``)."""
''', '''        """Every mode's edge 1, given ragged or packed, for ``y`` or the full weight: refused on both layouts (M2's
        edge-of-1 form; since K1's part 2 written out on the edge, ``np.broadcast_to``); on the uniform layout a list
        is refused first for its form (a ``TypeError``: the packed form only)."""
''', 'ed: edge of one, docstring')
t = sub(t, '''                    with self.subTest(order=repr(order), object=key, layout=layout, form=form.__name__):
                        with self.assertRaises(ValueError):
''', '''                    refused, words = ((TypeError, 'of the probe kind is one packed array') if (layout, form) == (
                        'uniform', list) else (ValueError, ''))
                    with self.subTest(order=repr(order), object=key, layout=layout, form=form.__name__):
                        with self.assertRaisesRegex(refused, words):
''', 'ed: edge of one, a list on the uniform layout')
t = sub(t, '''        """Given ragged, the edge 1 in some modes and ``N_i`` in others: refused (M2 broadcast the edges of 1 over
        ``N``; since K1's part 2 an edge of 1 is a size-1 structural axis)."""
''', '''        """Given ragged, the edge 1 in some modes and ``N_i`` in others: refused (M2 broadcast the edges of 1 over
        ``N``; since K1's part 2 an edge of 1 is a size-1 structural axis). On the ragged layout only: one packed
        array cannot hold them, and the uniform layout takes no other form."""
''', 'ed: mixed edges, docstring')
t = sub(t, '''                for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                    with self.subTest(order=repr(order), object=label, layout=layout):
''', '''                for layout, frame in (('ragged', self.frame),):
                    with self.subTest(order=repr(order), object=label, layout=layout):
''', 'ed: mixed edges, ragged only')
t = sub(t, '''        in one mode, a full weight with ``W`` of 1 in one mode and ``C`` of 1 in another. Refused on both layouts,
        naming ``np.broadcast_to``; on the uniform layout before the packing, whose own error would not name it."""
''', '''        in one mode, a full weight with ``W`` of 1 in one mode and ``C`` of 1 in another. Refused, naming
        ``np.broadcast_to``; on the ragged layout only (the uniform layout takes one packed array, which cannot hold
        them)."""
''', 'ed: different size-1 axes, docstring')
t = sub(t, '''            for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                with self.subTest(object=label, layout=layout):
''', '''            for layout, frame in (('ragged', self.frame),):
                with self.subTest(object=label, layout=layout):
''', 'ed: different size-1 axes, ragged only')
t = sub(t, '''        masked on entry as ``y``'s is. Given ragged (packed by the engine) the same. And the packed ``y`` alone, with
''', '''        masked on entry as ``y``'s is. And the packed ``y`` alone, with
''', 'ed: finite junk, docstring')
t = sub(t, '''            for form, (y_u, w_u) in (('packed, junk in the padding', (y_packed, w_packed)), ('ragged in', (y, weight))):
''', '''            for form, (y_u, w_u) in (('packed, junk in the padding', (y_packed, w_packed)),):
''', "ed: finite junk, the 'ragged in' row")
F[ED] = t

# ---------------------------------------------------------------------------------------------- test_sampling_functions
SF = 'tests/test_sampling_functions.py'
t = F[SF]
t = sub(t, '''                                with self.assertRaisesRegex(ValueError, r'core sizes of the frame: %s\\[%d\\] has shape'
                                                            % (name, i)):
''', '''                                words = (r'core sizes of the frame: %s\\[%d\\] has shape' % (name, i)
                                         if layout == 'ragged' else
                                         r"the frame's d and its core sizes: %s has shape" % name)
                                with self.assertRaisesRegex(ValueError, words):
''', "sf: E12's words")
t = sub(t, '''    """Each twin equals its ragged function on the real parts, whatever the padding holds; its padding is exactly
    zero; a probe output mirrors the sample's form."""
''', '''    """Each twin equals its ragged function on the real parts, whatever the padding holds; its padding is exactly
    zero; a probe output is packed. (A ragged sample or point is refused: ``test_ragged_sequences``'
    ``TestTheUniformBackend``.)"""
''', 'sf: twins, docstring')
t = sub(t, '''        """A twin's ``z``-typed output against the ragged one: probe mirrors (a tuple, or packed with zero padding)."""
        if kind != 'probe':
            self.assertLess(relerr(got, ref), 1e-12)
            return
        if not packed:
            self.assertIsInstance(got, tuple)
            self.assertEqual([np.shape(a) for a in got], [np.shape(a) for a in ref])
            self.assertLess(relerr(got, ref), 1e-12)
            return
''', '''        """A twin's ``z``-typed output against the ragged one: probe packed, with zero padding."""
        if kind != 'probe':
            self.assertLess(relerr(got, ref), 1e-12)
            return
''', 'sf: twins, assert_vectors')
t = sub(t, '''        s = jet_sample(kind, self.rng, order)
        yield 'ragged', s, False
        if kind != 'entries':
            yield 'packed', packed_with_garbage(s, self.N, len(order)), True
''', '''        s = jet_sample(kind, self.rng, order)
        if kind == 'entries':
            yield 'index', s, False                                                     # one integer array
        else:
            yield 'packed', packed_with_garbage(s, self.N, len(order)), True
''', 'sf: twins, the packed samples only')
F[SF] = t

# ------------------------------------------------------------------------------------------------ test_oracle_data_space
OD = 'tests/test_oracle_data_space.py'
t = F[OD]
t = sub(t, '''        through; a packed batch is kept as it is.''', '''        through; a packed batch is refused.''', 'od: PB docstring')
t = sub(t, '''                again = pack_batch(packed, NPACK)               # a packed object is kept as it is
                self.assertIs(again.full_weight, packed.full_weight)
                self.assertIs(again.y, packed.y)
''', '''                with self.assertRaisesRegex(TypeError, 'pack_batch: packs a ragged batch, once'):
                    pack_batch(packed, NPACK)                   # a packed batch: refused, it is packed once
''', 'od: B1')
t = sub(t, '''        slot). On a uniform frame: that block weight, a packed ``y`` with a ``W`` of 1, and a ragged ``y`` beside a
        packed sample whose mode 2 is wider than its ``N_2 = 3`` but within ``N = 6`` (checked before it is packed)."""
''', '''        slot). On a uniform frame: that block weight, a packed ``y`` with a ``W`` of 1, and a ragged ``y`` beside a
        packed sample (refused for its form, a ``TypeError`` naming ``pack_batch``: the batch is packed once)."""
''', 'od: O1 docstring')
t = sub(t, '''            ('uniform', 'a ragged y mode wider than its N_i, within N', xu.data, dc.replace(packed, y=wide),
             r'the data y of the probe kind \\(mode 2\\) has shape'),
''', '''            ('uniform', 'a ragged y on a uniform frame', xu.data, dc.replace(packed, y=wide),
             r'on a uniform frame the data y of the probe kind is one packed array'),         # O1: a TypeError
''', 'od: O1 row')
t = sub(t, '''                    wrong_container = label == 'a padded y on a ragged frame'
''', '''                    wrong_container = label in ('a padded y on a ragged frame', 'a ragged y on a uniform frame')
''', 'od: O1 a TypeError')
F[OD] = t

# ---------------------------------------------------------------------------------------- backend/test_uniform_fitting
UF = 'tests/backend/test_uniform_fitting.py'
t = F[UF]
t = sub(t, '''    """pack_sample(kind, order, sample, N) and pack_batch(batch, N), the forms of P16 (in place of the old kind
''', '''    """pack_batch(batch, N), the form of P16 (in place of the old kind
''', 'uf: docstring')
t = sub(t, '''        packed = uf.pack_sample('probe', (2,), ww, N)
''', '''        packed = uf.pack_batch(bfit.LeastSquaresBatch('probe', (2,), ww, None), N).sample
''', 'uf: the sample by pack_batch')
t = sub(t, '''        self.assertIs(uf.pack_sample('apply', (2,), packed, N), packed)               # a packed sample is kept
''', '', 'uf: pack_sample row 1')
t = sub(t, '''        index = np.stack([rng.integers(0, n, W) for n in shape])
        self.assertIs(uf.pack_sample('entries', (), index, N), index)
''', '', 'uf: pack_sample row 2')
t = sub(t, '''

class TestSlackPaddedStart(unittest.TestCase):''', '''

class TestPackBatchPacksARaggedBatchOnce(unittest.TestCase):
    """``pack_batch`` packs a ragged batch, and only that: each per-mode member packed alone, everything else good, is
    refused naming that member (a ``TypeError``); a batch with no per-mode member is a ``ValueError``; with ``N=None``
    the width is the largest mode size of its ragged members, so a probe batch of ``y`` alone packs. The packed
    members against a pad written here (``np.zeros`` and slice assignment, not the packer)."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.shape, self.W = (4, 6, 3), (2,)
        self.ww = [rng.standard_normal(self.W + (n,)) for n in self.shape]
        self.y = [rng.standard_normal(self.W + (n,)) for n in self.shape]
        self.full = [0.5 + rng.random((1, n)) for n in self.shape]

    def padded(self, arrays, N):
        out = np.zeros((len(arrays),) + arrays[0].shape[:-1] + (N,))
        for i, a in enumerate(arrays):
            out[i, ..., :a.shape[-1]] = a
        return out

    def test_each_member_packed_alone_is_refused(self):
        good = dict(sample=self.ww, y=self.y, full_weight=self.full)
        for member, name in (('sample', 'the sample'), ('y', 'y'), ('full_weight', 'the full weight')):
            given = dict(good, **{member: self.padded(good[member], 7)})
            with self.subTest(member=member):
                with self.assertRaisesRegex(TypeError, r'^pack_batch: packs a ragged batch, once: each per-mode member '
                                                       r'a tuple or a list of d arrays; %s is one array \\(packed '
                                                       r'already\\)$' % name):
                    uf.pack_batch(bfit.LeastSquaresBatch('probe', (), given['sample'], given['y'],
                                                         full_weight=given['full_weight']), 7)

    def test_a_batch_with_no_per_mode_member(self):
        for kind, what in (('probe', 'no sample, no y and no full weight'), ('apply', 'no sample'),
                           ('entries', 'no sample')):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, r'^pack_batch: this batch has no per-mode member \\(%s\\): there '
                                                        r'is nothing to pack$' % what):
                    uf.pack_batch(bfit.LeastSquaresBatch(kind, (), None, None))

    def test_the_width_and_the_packed_members(self):
        y_only = uf.pack_batch(bfit.LeastSquaresBatch('probe', (), None, self.y))          # N=None: y's largest
        self.assertIsNone(y_only.sample)
        self.assertTrue(np.array_equal(y_only.y, self.padded(self.y, max(self.shape))))
        packed = uf.pack_batch(bfit.LeastSquaresBatch('probe', (), self.ww, self.y, full_weight=self.full), 8)
        for got, ragged in ((packed.sample, self.ww), (packed.y, self.y), (packed.full_weight, self.full)):
            self.assertTrue(np.array_equal(got, self.padded(ragged, 8)))
        with self.assertRaisesRegex(ValueError, 'N = 5 is below the largest mode size'):
            uf.pack_batch(bfit.LeastSquaresBatch('probe', (), self.ww, self.y), 5)


class TestSlackPaddedStart(unittest.TestCase):''', 'uf: TestPackBatchPacksARaggedBatchOnce')
F[UF] = t

# ------------------------------------------------------------------------------------------------ the others
FS = 'tests/test_frontend_sampling.py'
t = F[FS]
t = sub(t, '''                        with self.assertRaisesRegex(ValueError, '^sampling_variables: every input must have the '
                                                                'sample stack W'):
''', '''                        with self.assertRaisesRegex(ValueError, '^sampling_variables: the packed sample must have '
                                                                'the mode axis, the 2 jet axes'):
''', "fs: E14's words")
F[FS] = t
SG = 'tests/test_sampling_graph.py'
t = F[SG]
t = sub(t, '''                ('f as a tuple', sv.HeldVariables(f=(f,)), r'the held f has shape tuple; expected \\(\\)'),
''', '', 'sg: the f row out of the ValueError loop')
t = sub(t, '''        with self.assertRaisesRegex(TypeError, 'held is a HeldVariables or None'):
''', '''        with self.subTest(case='f as a tuple'):                     # the wrong container: a TypeError
            with self.assertRaisesRegex(TypeError, r'the held f is one array of shape \\(\\); got a tuple of length 1'):
                sv.sampling_variables('probe', self.frame, self.ww, ('w',), held=sv.HeldVariables(f=(f,)))
        with self.assertRaisesRegex(TypeError, 'held is a HeldVariables or None'):
''', 'sg: E6')
F[SG] = t
SA = 'tests/test_sampling_apply.py'
t = F[SA]
t = sub(t, '''        with self.assertRaisesRegex(ValueError, 'the held z has shape tuple; expected ' + expected):  # probe's form
''', '''        with self.assertRaisesRegex(TypeError, 'the held z is one array of shape ' + expected
                                    + '; got a tuple of length 1'):                          # probe's form: E6
''', 'sa: E6')
F[SA] = t
PK = 'tests/test_packing.py'
t = F[PK]
t = sub(t, '''    def test_the_re_exports_are_the_same_functions(self):
        import t3toolbox.backend.ut3_operations as ut3_operations
        self.assertIs(packing.pack_vectors, ut3_operations.pack_vectors)
        self.assertIs(packing.unpack_vectors, ut3_operations.unpack_vectors)
''', '''    def test_the_packers_are_not_re_exported(self):
        """The packers are this module's only: ``ut3_operations`` has none of the four names it once exported."""
        import t3toolbox.backend.ut3_operations as ut3_operations
        for name in ('pack_vectors', 'unpack_vectors', 'is_packed', 'pack_if_ragged'):
            with self.subTest(name=name):
                self.assertFalse(hasattr(ut3_operations, name))
                self.assertNotIn(name, ut3_operations.__all__)


class TestABackendUsersWalk(unittest.TestCase):
    """A backend user with a uniform point and a uniform frame and ragged data, by backend functions only: check the
    ragged data against the frame's mode sizes and stack, pack them to the frame's padded width
    (``frame_padded_width``), sample with the uniform twins, unpack with the mode sizes: the ragged twins' values on
    the ragged objects."""

    def test_check_pack_sample_unpack(self):
        import t3toolbox.backend.fv_conversions as fv_conversions
        import t3toolbox.backend.probing as probing
        import t3toolbox.backend.sampling_variables as sv
        import t3toolbox.backend.t3_constructors as t3_constructors
        import t3toolbox.backend.ufv_conversions as ufv_conversions
        import t3toolbox.backend.ut3_conversions as ut3_conversions
        import t3toolbox.backend.ut3_sampling as ut3_sampling
        import t3toolbox.backend.utv_sampling as utv_sampling
        np.random.seed(0)
        rng = np.random.default_rng(0)
        x = t3_constructors.t3_corewise_randn((4, 5, 3), (2, 3, 2), (1, 2, 2, 1))
        u = ut3_conversions.t3_to_ut3(x, N=7)
        frame = fv_conversions.t3_corewise_frame(x)                         # (B, G, G, G): a frame, not orthogonal
        uframe = ufv_conversions.t3frame_to_ut3frame(frame, N=7)
        ww = [rng.standard_normal((2, n)) for n in sv.frame_shape(u)]
        c = [rng.standard_normal((2, n)) for n in sv.frame_shape(u)]
        packing.check_vectors(ww, (), sv.frame_shape(u))
        packing.check_probe_data(c, ww, (), sv.frame_stack_shape(u))
        N = sv.frame_padded_width(u)
        self.assertEqual((N, sv.frame_padded_width(uframe)), (7, 7))
        z = ut3_sampling.ut3_probe(u, packing.pack_vectors(ww, N=N))
        for a, b in zip(packing.unpack_vectors(z, sv.frame_shape(u)), probing.t3_probe(x, ww)):
            self.assertTrue(np.allclose(a, b))
        V, H, _, _ = utv_sampling.utv_probe_transpose(uframe, packing.pack_vectors(ww, N=N),
                                                       packing.pack_vectors(c, N=N))
        rV, rH = probing.tv_probe_transpose(frame, ww, c)
        for got, want in zip(list(V) + list(H), list(rV) + list(rH)):
            self.assertTrue(np.allclose(got[tuple(slice(0, s) for s in want.shape)], want))
''', 'pk: the re-exports gone; the walk')
F[PK] = t
DP = 'tests/test_data_preparation.py'
t = F[DP]
t = sub(t, '''                ('U6', ValueError, '%s: scales has shape %s; one scale per coordinate, packed (d, N)'
                 % (who, (len(x.shape), 2, N)), ut3.PackedVectors(np.ones((len(x.shape), 2, N)), tuple(x.shape)))]
''', '''                ('U6 (the backend S3)', ValueError, 'ut3_unscale_coordinates: scales has shape %s; one scale per '
                 'coordinate, packed: (d, N) = %s' % ((len(x.shape), 2, N), (len(x.shape), N)),
                 ut3.PackedVectors(np.ones((len(x.shape), 2, N)), tuple(x.shape)))]
''', "dp: U6 is the backend's S3")
F[DP] = t
IG = 'tests/test_import_graph.py'
t = F[IG]
t = sub(t, '''        self.assertEqual(GRAPH['t3toolbox.backend.data_preparation'],
                         {'t3toolbox.backend.common', 't3toolbox.backend.jets', 't3toolbox.backend.ut3_operations'})
''', '''        self.assertEqual(GRAPH['t3toolbox.backend.data_preparation'],
                         {'t3toolbox.backend.common', 't3toolbox.backend.jets', 't3toolbox.backend.packing'})

    def test_the_uniform_sampling_backend_does_not_import_ut3_operations(self):
        # the packers are packing's (the re-export from ut3_operations is gone): the engine, the oracle's module and
        # the twins import packing for them, if anything
        for module in ('sampling_variables', 'fitting', 'ut3_sampling', 'utv_sampling'):
            with self.subTest(module=module):
                self.assertNotIn('t3toolbox.backend.ut3_operations', GRAPH['t3toolbox.backend.' + module])
''', 'ig: data_preparation; the four modules')
F[IG] = t

# ------------------------------------------------------------------------------------------------ test_packed_frontend
# (the part R closer: the frontend's row U6 goes with R3; this test's U6 row now meets the backend's S3, as
# test_data_preparation's U6 row does. Not on part T's list; the build's light runs did not include this file.)
PF = 'tests/test_packed_frontend.py'
F[PF] = sub(F[PF], '''                ('U6', ValueError, r'UniformTuckerTensorTrain.unscale_coordinates: scales has shape \\(3, 2, 6\\)',
''', '''                ('U6 (the backend S3)', ValueError, r'ut3_unscale_coordinates: scales has shape \\(3, 2, 6\\); one '
                 r'scale per coordinate, packed: \\(d, N\\) = \\(3, 6\\)',
''', 'pf: U6 is the backend S3')
F.write()
