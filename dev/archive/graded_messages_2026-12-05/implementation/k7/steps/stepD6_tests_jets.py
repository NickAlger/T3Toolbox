"""K7 part D, step 6: ``tests/test_jets.py`` (K7_DESIGN_NOTE.md §2 D, S4; prose_edits.md §0 "Rows whose named fix was
'its .array'", §1.8).

- ``TestTheCarriedRefusals``: rows C3 and C8 take the new words (a ``PackedVectors`` is told its ``.unpack()`` only);
  their fix is ``.unpack()`` (the row that ran ``.array`` for ``r`` and the one that ran it for ``affine_jet`` with
  no direction now run ``.unpack()``); row C4 of a packed ``r`` takes C4c's words, its fix ``.array`` kept (a packed
  array of zero padding). The class docstring says so.
- ``test_the_named_fixes_on_hostile_PackedVectors`` (new): S4's fixes run on a ``PackedVectors`` with ``inf``,
  ``-inf`` and ``nan`` in its padding (``k7/s4_fixes.py``): ``.unpack()`` gives the ragged call (C3, C8); C4c's
  ``.array`` with finite junk in the weight's padding and zero padding in ``r`` gives the ragged call's real slots and
  zero padding, and with ``inf``/``nan`` there the real slots and a non-finite padding, which is what its words warn
  of. Real slots and padding are sliced here by the mode sizes.

    python3 -B stepD6_tests_jets.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_jets.py'
t = F[P]

t = sub(t, '''    end against the call it names (equal values). The probe converters name ``unpack_vectors`` for one packed array
    and a ``PackedVectors``' ``.unpack()``; the apply and entries faces name their probe twin; the functions that take
    both forms (``probe_data_metric``, ``affine_jet``) name both of a ``PackedVectors``' forms."""
''', '''    end against the call it names (equal values). The probe converters name ``unpack_vectors`` for one packed array
    and a ``PackedVectors``' ``.unpack()``; the apply and entries faces name their probe twin; the functions that take
    both forms (``probe_data_metric``, ``affine_jet``) name a ``PackedVectors``' ``.unpack()`` (K7: they hold no
    masks, so its ``.array``, whose padding may hold anything, is not a fix), and the full weight of a packed ``r``
    states that its padding must be finite; their fixes are also run on hostile objects
    (``test_the_named_fixes_on_hostile_PackedVectors``)."""
''', 'the docstring')
t = sub(t, "        pv_both = '; got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'\n", '',
        'pv_both')
t = sub(t, '''        # C3, C4: the probe metric takes both forms; a PackedVectors is told both
        metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)
        rows += [
            ('C3 probe_data_metric r a PackedVectors', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: metric(pv.array), lambda: metric(packed)),
            ('C3 probe_data_metric r a PackedVectors, the ragged fix', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_both,
             lambda: metric(pv.unpack()), lambda: metric(y)),
''', '''        # C3, C4: the probe metric takes both forms; a PackedVectors is told its .unpack()
        metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)
        rows += [
            ('C3 probe_data_metric r a PackedVectors', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: metric(pv.unpack()), lambda: metric(y)),
''', 'C3')
t = sub(t, '''            ('C4 probe_data_metric packed r, the full weight a PackedVectors',
             lambda: metric(packed, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its '
             '.array is the packed array)',
''', '''            ('C4 probe_data_metric packed r, the full weight a PackedVectors',
             lambda: metric(packed, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its '
             '.array is the packed array, whose padding must be finite: this function holds no masks)',
''', 'C4c')
t = sub(t, '''        # C8: affine_jet takes both forms; a PackedVectors, in either place, is told both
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
''', '''        # C8: affine_jet takes both forms; a PackedVectors, in either place, is told its .unpack()
        pw = ut3.PackedVectors.pack(ww)
        rows += [
            ('C8 affine_jet ww a PackedVectors', lambda: jets.affine_jet(pw, ww), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(pw.unpack(), ww), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet a direction a PackedVectors', lambda: jets.affine_jet(ww, pw), TypeError,
             'affine_jet: direction 0 is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(ww, pw.unpack()), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet no direction, ww a PackedVectors', lambda: jets.affine_jet(pw), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(pw.unpack()), lambda: jets.affine_jet(ww)),
        ]
''', 'C8')
t = sub(t, '''    def test_every_refusal_with_its_words_and_its_fix(self):
        for label, call, error, words, fix, reference in self.rows():
            with self.subTest(row=label):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    call()
                if fix is not None:
                    self.assertTrue(same_values(fix(), reference()))


class TestTheModule(unittest.TestCase):
''', '''    def test_every_refusal_with_its_words_and_its_fix(self):
        for label, call, error, words, fix, reference in self.rows():
            with self.subTest(row=label):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    call()
                if fix is not None:
                    self.assertTrue(same_values(fix(), reference()))

    def test_the_named_fixes_on_hostile_PackedVectors(self):
        """K7 (S4): the fixes the words name, on ``PackedVectors`` with ``inf``, ``-inf`` and ``nan`` in the padding."""
        rng = np.random.default_rng(40)
        order = (2,)
        y = [rng.standard_normal((3, 7, N)) for N in SHAPE]
        full = [1.0 + rng.random((3, 1, N)) for N in SHAPE]
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)

        def hostile(vectors, finite):
            """``PackedVectors.pack(vectors)`` with junk in every padded slot: finite, or inf, -inf and nan."""
            pv = ut3.PackedVectors.pack(vectors)
            a = np.array(pv.array, copy=True)
            for i, N in enumerate(SHAPE):
                n = a[i, ..., N:].size
                a[i, ..., N:] = (1e3 * (1.0 + rng.random(n)) if finite else
                                 np.resize([np.inf, -np.inf, np.nan], n)).reshape(a[i, ..., N:].shape)
            self.assertTrue(finite or np.isnan(a).any() and np.isinf(a).any())     # the junk landed
            return ut3.PackedVectors(a, pv.mode_sizes)

        with self.subTest(row='C3'):
            self.assertTrue(same_values(metric(hostile(y, False).unpack()), metric(y)))
        with self.subTest(row='C8'):
            self.assertTrue(same_values(jets.affine_jet(hostile(ww, False).unpack(), ww), jets.affine_jet(ww, ww)))
            self.assertTrue(same_values(jets.affine_jet(ww, hostile(ww, False).unpack()), jets.affine_jet(ww, ww)))
        r = np.zeros((3, 3, 7, max(SHAPE)))                                          # r packed, zero padding
        for i, N in enumerate(SHAPE):
            r[i, ..., :N] = y[i]
        want = metric(y, full)
        for finite in (True, False):
            with self.subTest(row='C4c', junk='finite' if finite else 'inf and nan'), np.errstate(invalid='ignore'):
                out = metric(r, hostile(full, finite).array)
                self.assertTrue(same_values([out[i, ..., :N] for i, N in enumerate(SHAPE)], want))     # real slots
                padding = np.concatenate([out[i, ..., N:].ravel() for i, N in enumerate(SHAPE)])
                self.assertTrue(padding.size > 0)
                if finite:
                    self.assertTrue(np.all(padding == 0))
                else:
                    self.assertFalse(np.all(np.isfinite(padding)))                    # what the words warn of


class TestTheModule(unittest.TestCase):
''', 'the hostile fixes')
F[P] = t
F.write()
