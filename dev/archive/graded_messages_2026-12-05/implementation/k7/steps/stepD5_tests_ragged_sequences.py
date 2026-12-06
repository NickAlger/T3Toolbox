"""K7 part D, step 5: ``tests/test_ragged_sequences.py`` (K7_DESIGN_NOTE.md §2 D, §5; prose_edits.md §0).

- F1 to F4: K5's pinned ``TestTheUniformBackend.test_a_store_given_as_a_sequence_of_cores`` is replaced, knowingly,
  by ``test_F1_to_F4_a_store_in_the_other_layout_s_form`` (every row's whole message through the engine, the twin of
  its module, the oracle and ``frame_stack_shape``; each fix run to its end) and
  ``test_F1_a_jax_array_or_a_tracer_as_a_store_is_one_array`` (``new_tests/ragged_sequences_F1_F4.py.txt``).
- E7: ``test_E6_E7_...``'s two rows of a ``PackedVectors`` held where one array with no mode axis is due take the
  new words; the fix (one array of the shape) is run for the probe kind's ``f`` too.
- E8, E9: ``test_E8_E9_E10_...``'s fixes name the frame's widths (here the defaults, read off the ragged frame and
  point); ``test_E8_E9_the_fix_names_the_frame_s_widths`` (new, ``new_tests/ragged_sequences_E8_E9.py.txt``) runs the
  fixes as named on a frame padded unequally and a point padded wider.
- F6: ``TestASampleMemberThatIsNotAnArray`` (new, ``new_tests/ragged_sequences_F6.py.txt``), at the end.
- The imports the new tests need (the two converter modules), and a helper ``_leaves`` (the arrays of a nested
  result, in order).

    python3 -B stepD5_tests_ragged_sequences.py TREE
"""
import pathlib
import sys

from _edit import Files, between, sub

F = Files(sys.argv[1])
P = 'tests/test_ragged_sequences.py'
NEW = pathlib.Path(__file__).parent / 'new_tests'
t = F[P]

# ------------------------------------------------------------------------------------------------- imports, helper
t = sub(t, 'import t3toolbox.backend.utv_sampling as utv_sampling\n',
        'import t3toolbox.backend.utv_sampling as utv_sampling\n'
        'import t3toolbox.backend.ufv_conversions as ufv_conversions\n'
        'import t3toolbox.backend.ut3_conversions as ut3_conversions\n', 'the imports')
t = sub(t, '''def _flat(cores):
    return list(cores[0]) + list(cores[1])
''', '''def _flat(cores):
    return list(cores[0]) + list(cores[1])


def _leaves(value):
    \'\'\'The arrays of a nested tuple or list of arrays, in order.\'\'\'
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [np.asarray(value)]
''', 'the helper')
# test_ragged_sequences.py imports ut3_conversions locally in test_S1_S2_S3 too: that line stays (it is harmless).

# ------------------------------------------------------------------------------------------------------------- E7
t = sub(t, '''                self.refused(TypeError, 'sampling_variables: the held f is one array of shape ()',
                             'got a PackedVectors (an apply or entries c has no mode axis: its .array is not one '
                             'either)',
                             lambda: sv.sampling_variables('probe', point, ww, ('w',), held=sv.HeldVariables(
                                 f=self.packed_vectors(np.zeros((3, 7))))))
''', '''                self.refused(TypeError, 'sampling_variables: the held f is one array of shape ()',
                             'got a PackedVectors (the held f has no mode axis; a PackedVectors holds a per-mode '
                             'object)',
                             lambda: sv.sampling_variables('probe', point, ww, ('w',), held=sv.HeldVariables(
                                 f=self.packed_vectors(np.zeros((3, 7))))))
                (got,) = sv.sampling_variables('probe', point, ww, ('f',), held=sv.HeldVariables(f=f_))   # the fix
                self.assertEqual(float(got), float(f_))
''', 'E7 f')
t = sub(t, '''                     'got a PackedVectors (an apply or entries c has no mode axis: its .array is not one either)',
''', '''                     'got a PackedVectors (the held Jp has no mode axis; a PackedVectors holds a per-mode object)',
''', 'E7 Jp')

# ---------------------------------------------------------------------------------------------------------- E8, E9
t = sub(t, '''        fix8 = ("a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations converts "
                'ragged variations')
        fix9 = "a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3 converts a ragged one"
''', '''        widest = lambda store, axis: max(np.shape(core)[axis] for core in store)    # the default widths
        nD, nU = widest(self.rf.data[0], -2), widest(self.rf.data[1], -2)
        rL, rR = widest(self.rf.data[2], -3), widest(self.rf.data[3], -3)
        fix8 = ("a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations("
                "variations, N=7, nD=%d, nU=%d, rL=%d, rR=%d) converts ragged variations at this frame's widths"
                % (nD, nU, rL, rR))
        n, r = widest(self.x.data[0], -2), max(widest(self.x.data[1], -3), widest(self.x.data[1], -1))
        fix9 = ("a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3(direction, N=7, "
                "n=%d, r=%d) converts a ragged one at this frame's widths" % (n, r))
''', 'E8 E9 the words')
t = sub(t, '''        self.refused(TypeError, words, 'got a PackedVectors (its .array is the packed array)',
                     lambda: sv.sampling_variables('probe', self.uf.data, packed_ww, ('z',),
                                                   Vc=self.packed_vectors(Vc_u)))
''', '''        self.refused(TypeError, words, 'got a PackedVectors (its .array is the packed array)',
                     lambda: sv.sampling_variables('probe', self.uf.data, packed_ww, ('z',),
                                                   Vc=self.packed_vectors(Vc_u)))
''' + (NEW / 'ragged_sequences_E8_E9.py.txt').read_text(), 'E8 E9 the new test')

# ------------------------------------------------------------------------------------------- F1 to F4 (K5's test)
t = between(t, '    def test_a_store_given_as_a_sequence_of_cores(self):\n',
            '    def test_each_twin_refuses_each_of_its_per_mode_arguments(self):\n',
            (NEW / 'ragged_sequences_F1_F4.py.txt').read_text() + '\n', 'F1 to F4')

# ------------------------------------------------------------------------------------------------------------- F6
t = t.rstrip('\n') + '\n' + (NEW / 'ragged_sequences_F6.py.txt').read_text()

F[P] = t
F.write()
