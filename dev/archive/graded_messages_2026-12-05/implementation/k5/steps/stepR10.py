"""K5 part R, step 10: four minors of part R's build review (``K5_partR_REVIEW_r1.md`` §9, items 1, 2, 4 and 6; the
orchestrator's ruling, 2026-12-04). After R9. Annotations, two comment columns and test rows: no value, message or
behaviour changes.

- Minor 1, ``numbers.Number`` in the unions of ``y``, the full weight and ``r`` that part R wrote, where a Python number
  runs (``z``'s shape ``()``: apply or entries with ``W = C = ()``; measured, ``K5_partR_FIX_r1.md``), as the rule
  core's own annotation (``packing._check_against_z``) writes it: the engine's and ``computed_names``' ``y`` and
  ``full_weight``; in ``sampling_steps`` the six ``full_weight`` unions, ``r_step``'s ``y``, ``f_step``'s and
  ``r_block_sumsq_step``'s ``r``, and the ``value`` of ``_modes`` and ``_weighted_sum`` (``r`` flows there).
  ``sampling_steps`` imports ``numbers``. Each type stays on its own line, its comment wrapped below it: no column
  moves. Left: the ``RaggedOrPacked`` ones (form in, form out; a number in gives an array out) and ``Jp``.
- Minor 2, ``t3toolbox/optimizers.py``: the two ``# an old packed dataset, to its modes`` back in their column (R3's
  repointing to ``packing.unpack_vectors``, 7 characters shorter, had moved them).
- Minor 4, ``test_a_store_given_as_a_sequence_of_cores``: the error is asserted not yet the library's (its message does
  not start with ``sampling_variables:``), so that K7's refusal changes this test knowingly.
- Minor 6, three test gaps (the reviewer's mutants F2, D7, C8): S3 with scales of another ``d``, ``(1, N)`` and
  ``(d - 1, N)``; ``TestTheUniformBackend.refused`` asserts that the message ENDS with the fix it is given (it was
  ``assertIn``: a wrong name extending the right one passed), the four fixes that stopped short of the end given to the
  end; E1 with ``y`` given, the ragged sample at the modes' widths and at the padded width.
- The orchestrator's addition (after the review of this step): ``_check_data_space``'s ``value`` its own
  blank-delimited group, as ``packing._check_data`` gives it (two blank lines; no column moves).

    python3 -B stepR10.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

U2 = 'typ.Union[typ.Sequence[NDArray], NDArray]'
U3 = 'typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]'

# ------------------------------------------------------------------------------------------- minor 1: the engine
SV = 't3toolbox/backend/sampling_variables.py'
t = F[SV]
for name, after in (('y', '# presence only'), ('full_weight', '# not read'), ('y', '# the data: Y*, z\'s shape'),
                    ('full_weight', '# one per measured number')):
    line = '        %-19styp.Optional[%s] = None,\n' % (name + ':', U2)
    t = sub(t, line + ' ' * 61 + after, line.replace(U2, U3) + ' ' * 61 + after, 'sv: %s %s' % (name, after))
F[SV] = t

# ------------------------------------------------------------------------------------------- minor 1: the steps
SS = 't3toolbox/backend/sampling_steps.py'
t = F[SS]
t = sub(t, '''"""
import typing as typ
''', '''"""
import numbers
import typing as typ
''', 'ss: import numbers')
t = sub(t, '        full_weight:   typ.Optional[%s],\n' % U2, '        full_weight:   typ.Optional[%s],\n' % U3,
        'ss: the six full weights', count=6)
t = sub(t, '        r:             %s,\n' % U2, '        r:             %s,\n' % U3, 'ss: f_step, r_block_sumsq_step r',
        count=2)
t = sub(t, '        y:      %s,\n' % U2, '        y:      %s,\n' % U3, "ss: r_step's y")
t = sub(t, '        value:         %s,\n' % U2, '        value:         %s,\n' % U3, 'ss: _modes, _weighted_sum value',
        count=2)
F[SS] = t

# ------------------------------------------------------------------------------------------- minor 2: two columns
OP = 't3toolbox/optimizers.py'
t = F[OP]
t = sub(t, '            data = packing.unpack_vectors(data, shape)     # an old packed dataset, to its modes\n',
        '            data = packing.unpack_vectors(data, shape)            # an old packed dataset, to its modes\n',
        'op: the plain kinds')
t = sub(t, '        data = packing.unpack_vectors(data, shape)         # an old packed dataset, to its modes\n',
        '        data = packing.unpack_vectors(data, shape)                # an old packed dataset, to its modes\n',
        'op: the derivative kinds')
F[OP] = t

# ------------------------------------------------------------------------------------------- minors 4 and 6: tests
RS = 'tests/test_ragged_sequences.py'
t = F[RS]

# D7: the helper asserts the end of the message exactly
t = sub(t, '''        """``call`` raises ``exception``, its message's words before the first ``;`` exactly ``words``, and naming
        ``fix`` (None: no fix asserted)."""
        with self.assertRaises(exception) as caught:
            call()
        message = str(caught.exception)
        self.assertEqual(message.split(';')[0], words, message)
        if fix is not None:
            self.assertIn(fix, message)
''', '''        """``call`` raises ``exception``, its message's words before the first ``;`` exactly ``words``, and its
        message ending with ``fix`` exactly (None: no fix asserted): a name that extends the right one fails."""
        with self.assertRaises(exception) as caught:
            call()
        message = str(caught.exception)
        self.assertEqual(message.split(';')[0], words, message)
        if fix is not None:
            self.assertTrue(message.endswith(fix), (fix, message))
''', 'rs: refused asserts the end')
t = sub(t, '''        fix8 = "a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations"
        fix9 = "a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3"
''', '''        fix8 = ("a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations converts "
                'ragged variations')
        fix9 = "a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3 converts a ragged one"
''', 'rs: fix8, fix9 to the end')
t = sub(t, """                                        '(d,)+F_in+W+(N,)', 'got a float; pack them once with packing.pack_vectors(',
""", """                                        '(d,)+F_in+W+(N,)',
                             'got a float; pack them once with packing.pack_vectors(ww, N=7)',
""", 'rs: a float sample, its fix to the end')
t = sub(t, """        self.refused(TypeError, 'sampling_variables: on a uniform frame the entries index is one integer array, '
                                '(d,)+W', 'got a float; pack', lambda: sv.sampling_variables('entries', self.u.data,
                                                                                             1.0, ('z',)))
""", """        self.refused(TypeError, 'sampling_variables: on a uniform frame the entries index is one integer array, '
                                '(d,)+W', "got a float; pack numpy's multi-index with packing.pack_index(index)",
                     lambda: sv.sampling_variables('entries', self.u.data, 1.0, ('z',)))
""", 'rs: a float index, its fix to the end')

# C8: E1 with y given
t = sub(t, '''                (z_pv,) = sv.sampling_variables(kind, self.u.data, pv.array, ('z',), order=order)
                self.assertTrue(np.array_equal(z_pv, z))
''', '''                (z_pv,) = sv.sampling_variables(kind, self.u.data, pv.array, ('z',), order=order)
                self.assertTrue(np.array_equal(z_pv, z))
        # y given (f wanted): the sample is refused all the same, also a ragged one of the padded width
        y, at_N = packing.pack_vectors(self.y, N=7), [self.rng.standard_normal(self.W + (7,)) for _ in self.SHAPE]
        for widths, ww in (("the modes'", self.ww), ('the padded', at_N)):
            with self.subTest(y='given', widths=widths):
                self.refused(TypeError, 'sampling_variables: on a uniform frame the input jets are one packed array, '
                                        '(d,)+F_in+W+(N,)',
                             'got a list (ragged); pack them once with packing.pack_vectors(ww, N=7)',
                             lambda: sv.sampling_variables('probe', self.u.data, list(ww), ('f',), y=y))
''', 'rs: E1 with y given')

# F2: S3 with scales of another d
t = sub(t, '''        self.refused(ValueError, 'ut3_unscale_coordinates: scales has shape (3, 6)', 'packed: (d, N) = (3, 7)',
                     lambda: prep.ut3_unscale_coordinates(self.u.data, packing.pack_vectors(scales, N=6)))
''', '''        self.refused(ValueError, 'ut3_unscale_coordinates: scales has shape (3, 6)', 'packed: (d, N) = (3, 7)',
                     lambda: prep.ut3_unscale_coordinates(self.u.data, packing.pack_vectors(scales, N=6)))
        for d in (1, 2):                                        # another d: (1, N) would broadcast, never allowed
            self.refused(ValueError, 'ut3_unscale_coordinates: scales has shape (%d, 7)' % d, 'packed: (d, N) = (3, 7)',
                         lambda: prep.ut3_unscale_coordinates(self.u.data, packed[:d]))
''', 'rs: S3 of another d')

# minor 4: the store test pins "not yet the library's"
t = sub(t, '''        ("inhomogeneous shape"), numpy 1.22 builds an object array and the engine's reader raises an ``IndexError``.
        The test pins that it errors, not numpy's choice of type."""''', '''        ("inhomogeneous shape"), numpy 1.22 builds an object array and the engine's reader raises an ``IndexError``.
        The test pins that it errors, and that the error is not yet the library's (its message does not start with
        ``sampling_variables:``), not numpy's choice of type."""''', 'rs: the store test, its docstring')
t = sub(t, '''        with self.assertRaises((ValueError, IndexError)):
            sv.sampling_variables('probe', (D, list(self.rf.data[1]), L, R) + rest, packed_ww, ('z',))
''', '''        with self.assertRaises((ValueError, IndexError)) as caught:
            sv.sampling_variables('probe', (D, list(self.rf.data[1]), L, R) + rest, packed_ww, ('z',))
        self.assertFalse(str(caught.exception).startswith('sampling_variables:'), str(caught.exception))
''', "rs: the store test, not the library's message")
F[RS] = t

# ------------------------------------------------------------------------------------------- the orchestrator's addition
# _check_data_space's long value gets its own blank-delimited group, as packing._check_data gives the same argument
# (its comment at 80 beside neighbours at 44 was the staircase): two blank lines, no column moves.
F[SV] = sub(F[SV], '''        setting:   _Setting,
        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight, as given
        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
''', '''        setting:   _Setting,

        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight, as given

        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
''', 'sv: _check_data_space, value its own group')
F.write()
