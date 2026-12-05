"""K7 part D, step 11 (decision 182, after the scratch-copy proof): two small library additions and their test rows.

1. **The guard's words for a frame padded wider** (``t3toolbox/fitting.py::_require_at_frame``, the build reviewer's
   preparation): a trial tangent at the model's frame padded to other widths (the same real slots, larger
   supercores) is refused, rightly, but step D1's words for it were "other rank masks", false there (until K7:
   "different core shapes"). The guard now compares the mode sizes and the rank masks only once the four supercores'
   shapes agree; a difference of shape is left to the structural shape compare below it, with today's words. The
   docstring says so. Test: ``TestTheUniformSameFrameGuard.test_a_frame_padded_wider_keeps_the_words_of_core_shapes``,
   in safe mode, unsafe mode and under ``jax.jit``.
2. **A number as a member of a ragged sample on the oracle's sums-only route** (the part D implementer's finding):
   ``sampling_variables._require_ragged_engine_sample`` refuses a member with no axis (a number, a 0-d array) with the
   engine's own ``ValueError`` and words (those of ``_check_stacks``' rank check, which it reached first until now),
   so that a batch gets one verdict whatever is asked of it, ``f`` or ``y_block_sumsq``. The reader takes the jet
   shape (``order``) for the words' count of jet axes; the engine passes its ``order``, the oracle the batch's. A
   member with one axis and ``W = ()`` is legal and still runs. Tests: ``TestASampleMemberThatIsNotAnArray``'s number
   test runs through the sums-only route too (a number in mode 1 and in mode 0, a 0-d array, a jet shape ``(1,)``),
   with the whole message; and the legal one-axis members run.

    python3 -B stepD11_shapes_first_and_a_number.py TREE       (after D1 to D10)
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ============================================================================== 1. the guard: shapes first (fitting)
P = 't3toolbox/fitting.py'
t = F[P]
t = sub(t, """    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: the mode sizes and the rank masks compared first (structural, always: different masks are
    a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since the
    tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.'''
    if _is_uniform_frame(frame) and isinstance(p.frame, ubv.UT3Frame):
        if p.frame is not frame and (tuple(p.frame.shape) != tuple(frame.shape) or p.frame.masks != frame.masks):
""", """    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: once the four supercores' shapes agree (frames padded to other widths are refused below, as
    of different core shapes), the mode sizes and the rank masks are compared (structural, always: different masks
    are a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since
    the tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.'''
    if _is_uniform_frame(frame) and isinstance(p.frame, ubv.UT3Frame):
        same_shapes = all(np.shape(u) == np.shape(v) for u, v in zip(p.frame.data[:4], frame.data[:4]))
        if p.frame is not frame and same_shapes and (tuple(p.frame.shape) != tuple(frame.shape)
                                                     or p.frame.masks != frame.masks):
""", 'the guard')
F[P] = t

# ========================================================================= 2. a number on the sums-only route (reader)
P = 't3toolbox/backend/sampling_variables.py'
t = F[P]
t = sub(t, """        d:       int,                                    # the frame's number of modes
) -> None:
    '''The sample on a ragged frame, as the engine reads it on entry: a tuple or a list (one array, packed, is a
    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); the input jets' members by
    ``packing._is_member`` (a ``TypeError``), the entries index's after (``packing._require_index_members``). Also
""", """        d:       int,                                    # the frame's number of modes
        order:   typ.Tuple[int, ...],                    # the jet shape, m = len(order): the words for a number
) -> None:
    '''The sample on a ragged frame, as the engine reads it on entry: a tuple or a list (one array, packed, is a
    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); the input jets' members by
    ``packing._is_member`` (a ``TypeError``), and a member with no axis, a number, in the words of the engine's rank
    check of an input (a ``ValueError``); the entries index's after (``packing._require_index_members``). Also
""", 'the reader: signature and docstring')
t = sub(t, """            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
""", """            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
            if np.ndim(w) == 0:                         # a number: the words of _check_stacks' rank check
                raise ValueError('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] '
                                 'has shape (), where W = %s, so %d jet axes, W and the mode edge are expected'
                                 % (i, tuple(np.shape(sample[0])[len(order):-1]), len(order)))
""", 'the reader: a number')
t = sub(t, "        _require_ragged_engine_sample(kind, sample, d)  # the container, then an index's count\n",
        "        _require_ragged_engine_sample(kind, sample, d, order)   # the container, the members, an index's count\n",
        'the engine call')
F[P] = t
P = 't3toolbox/backend/fitting.py'
F[P] = sub(F[P], "                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]))\n",
           "                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]),\n"
           "                                                                 batch.order)\n", 'the oracle call')

# ===================================================================================================== the tests
P = 'tests/test_fitting.py'
t = F[P]
t = sub(t, """    slot stays the numerical guard's: refused in safe mode, skipped in unsafe mode. The real slots of each supercore
    are read off the frame's masks and mode sizes, here.'''
""", """    slot stays the numerical guard's: refused in safe mode, skipped in unsafe mode. A frame padded to other widths
    (the same real slots, larger supercores) is refused in every mode with the words of a difference of core shapes,
    as before K7. The real slots of each supercore are read off the frame's masks and mode sizes, here.'''
""", 'G1 docstring')
t = sub(t, """    def test_a_frame_of_other_mode_sizes_is_refused_in_every_mode(self):
""", """    def test_a_frame_padded_wider_keeps_the_words_of_core_shapes(self):
        wide = ubv.UT3Frame.from_t3frame(self.frame.to_t3frame(), N=7, nD=5, nU=5, rL=5, rR=5)
        p = ut3m.UNIFORM_MANIFOLD.randn(wide)
        words = ("trial tangent must live at the model's frame: its frame has different core shapes (((3, 5, 7), "
                 '(3, 5, 5, 5), (3, 5, 5, 5), (3, 5, 5, 5)) vs ((3, 4, 7), (3, 4, 4, 4), (3, 4, 4, 4), (3, 4, 4, 4)))')
        with self.subTest(mode='safe'):
            self.refused(lambda: self.model.gn_hessian(p), words)
        with self.subTest(mode='unsafe'):
            with safety.unsafe():
                self.refused(lambda: self.model.gn_hessian(p), words)
        if jax_available:
            import jax
            with self.subTest(mode='jit'):
                self.refused(lambda: jax.jit(lambda m, q: m.gn_hessian(q).variations.data[0])(self.model, p), words)

    def test_a_frame_of_other_mode_sizes_is_refused_in_every_mode(self):
""", 'G1 the wider frame')
F[P] = t

P = 'tests/test_ragged_sequences.py'
t = F[P]
t = sub(t, """    ``ValueError``, and the oracle's own sums ran on all five). The fix, the member as an array, gives the call on
    arrays. A number keeps the shape's ``ValueError``; the entries index's members may still be lists (K3); a traced
    sample runs under ``jax.jit``.\"\"\"
""", """    ``ValueError``, and the oracle's own sums ran on all five). The fix, the member as an array, gives the call on
    arrays. A number (or a 0-d array) keeps the engine's ``ValueError`` and words, now on the oracle's own sums too
    (decision 182; they ran on it), while members of one axis at ``W = ()`` still run; the entries index's members may
    still be lists (K3); a traced sample runs under ``jax.jit``.\"\"\"
""", 'F6 docstring')
t = sub(t, """    def test_a_number_keeps_the_shape_s_value_error(self):
        '''Where the members' shapes are read: the oracle's own sums read none of them (only W, off the first), and a
        number passes ``packing._is_member``, so they run on it, as before K7.'''
        for label, call in self.calls()[:-1]:
            with self.subTest(call=label):
                with self.assertRaises(ValueError) as caught:
                    call([self.ww[0], 3.0, self.ww[2]])
                self.assertTrue(str(caught.exception).startswith('sampling_variables: every input must have the '
                                                                 'sample stack W'), str(caught.exception))
""", """    def test_a_number_keeps_the_engine_s_value_error_on_every_query(self):
        words = ('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] has shape (), '
                 'where W = %s, so %d jet axes, W and the mode edge are expected')
        for label, call in self.calls():
            for given, sample, expected in (('a number in mode 1', [self.ww[0], 3.0, self.ww[2]], words % (1, (6,), 0)),
                                            ('a 0-d array in mode 1', [self.ww[0], np.array(3.0), self.ww[2]],
                                             words % (1, (6,), 0)),
                                            ('a number in mode 0', [3.0, self.ww[1], self.ww[2]], words % (0, (), 0))):
                with self.subTest(call=label, member=given):
                    with self.assertRaises(ValueError) as caught:
                        call(sample)
                    self.assertEqual(str(caught.exception), expected)
        jets_ = [self.rng.standard_normal((2, 6, n)) for n in self.SHAPE]           # a jet shape (1,): F_in = (2,)
        y = [self.rng.standard_normal((2, 6, n)) for n in self.SHAPE]
        batch = LeastSquaresBatch('probe', (1,), (jets_[0], 3.0, jets_[2]), tuple(y))
        for want in (('f',), ('y_block_sumsq',)):
            with self.subTest(order=(1,), want=want):
                with self.assertRaises(ValueError) as caught:
                    LeastSquaresOracle().query(self.x.data, batch, want)
                self.assertEqual(str(caught.exception), words % (1, (6,), 1))

    def test_members_of_one_axis_at_W_empty_still_run(self):
        '''W = (): each member one axis, its mode edge (not a number): every query runs, as before.'''
        ww = [self.rng.standard_normal((n,)) for n in self.SHAPE]
        y = tuple(self.rng.standard_normal((n,)) for n in self.SHAPE)
        (sums, f), _ = LeastSquaresOracle().query(self.x.data, LeastSquaresBatch('probe', (), tuple(ww), y),
                                                  ('y_block_sumsq', 'f'))
        self.assertEqual((np.shape(sums), np.shape(f)), ((3,), ()))
        self.assertEqual([np.shape(z) for z in probing.t3_probe(self.x.data, ww)], [(n,) for n in self.SHAPE])
""", 'F6 the number')
F[P] = t
F.write()
