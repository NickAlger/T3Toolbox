#!/usr/bin/env python3
"""K7 part D's mutants (K7_DESIGN_NOTE.md §5 "Mutants for the build"): one per change of part D, in the form of
``k6/mutants_A.py``. Each is applied to TREE in place (a scratch tree remade with part D's steps D1 to D10), every
edit asserted to apply exactly once, the named tests run, the files restored. D11a and D11b are step D11's
(decision 182).

    python3 -B mutants_D.py TREE PYTHON [NAME ...]

A mutant is KILLED only when a test fails (a FAILED node or a SUBFAILED subtest: pytest's summary says "failed"); a
non-zero exit with no failure is ERROR (a broken mutant), not a kill. Prints one line per mutant: its verdict and
pytest's summary line. The texts with no behaviour (G-3's two sentences, the ``corewise_equal`` docstrings, the
``Raises`` items, ``frame_form``'s paragraph) have no mutant: no test reads a docstring.
"""
import pathlib
import subprocess
import sys

ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
SV, FI = 't3toolbox/backend/sampling_variables.py', 't3toolbox/fitting.py'
JE, DP = 't3toolbox/backend/jets.py', 't3toolbox/backend/data_preparation.py'
RS = 'tests/test_ragged_sequences.py::'
UB = RS + 'TestTheUniformBackend::'
G1T = ['tests/test_fitting.py::TestTheUniformSameFrameGuard']
STORES = [UB + 'test_F1_to_F4_a_store_in_the_other_layout_s_form']
F6T = [RS + 'TestASampleMemberThatIsNotAnArray']
E7T = [UB + 'test_E6_E7_a_held_variable_due_as_one_array']
E89T = [UB + 'test_E8_E9_E10_the_directions_and_Vc', UB + 'test_E8_E9_the_fix_names_the_frame_s_widths']
CT = ['tests/test_jets.py::TestTheCarriedRefusals']
F5T = ['tests/test_data_preparation.py::TestTheRaggedOnlyHelpers']
CARRIED = 'tests/test_sampling_uniform.py::TestTheCarriedCases::'

F6_CHECK = """    if kind != 'entries':                               # the input jets' members, by the layer's rule (F6)
        for i, w in enumerate(sample):
            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
            if np.ndim(w) == 0:                         # a number: the words of _check_stacks' rank check
                raise ValueError('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] '
                                 'has shape (), where W = %s, so %d jet axes, W and the mode edge are expected'
                                 % (i, tuple(np.shape(sample[0])[len(order):-1]), len(order)))
"""
COND = ('(tuple(p.frame.shape) != tuple(frame.shape)\n'
        '                                                     or p.frame.masks != frame.masks):')
NUMBER = F6_CHECK[F6_CHECK.index('            if np.ndim(w) == 0:'):]


def rescaling_without_members(fn, next_line):
    return ('F5b %s without _require_sample_members' % fn, DP,
            [("    _require_ragged(sample, name, 'sample')\n    _require_sample_members(sample, name)\n" + next_line,
              "    _require_ragged(sample, name, 'sample')\n" + next_line)], F5T)


MUTANTS = [   # (name, file, [(old, new), ...], tests)
    ('D11a the guard compares the masks before the supercores\' shapes (the words for a wider frame)', FI,
     [('        if p.frame is not frame and same_shapes and (tuple(p.frame.shape) != tuple(frame.shape)\n',
       '        if p.frame is not frame and (tuple(p.frame.shape) != tuple(frame.shape)\n')], G1T),
    ('D11b the reader without the number check (the oracle\'s own sums run on it)', SV, [(NUMBER, '')], F6T),
    ('G1a the guard compares the frames unmasked', FI,
     [('        a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)\n',
       '        a, b = frame.data[:4], p.frame.data[:4]\n')], G1T),
    ('G1b the guard without the rank masks\' compare', FI,
     [(COND, '(tuple(p.frame.shape) != tuple(frame.shape)):')], G1T),
    ('G1c the guard without the mode sizes\' compare', FI,
     [(COND, '(p.frame.masks != frame.masks):')], G1T),
    ('F14u frame_form without the uniform layout\'s store check', SV,
     [('        if uniform and not is_ndarray(store):', '        if False and uniform and not is_ndarray(store):')],
     STORES),
    ('F14r frame_form without the ragged layout\'s store check', SV,
     [('        if not uniform and not isinstance(store, (tuple, list)):',
       '        if False and not uniform and not isinstance(store, (tuple, list)):')], STORES),
    ('F5 the frontend rescalings without _require_sample_members', FI,
     [("    backend_jets._require_sample_members(sample, name)\n", '')], F5T),
    rescaling_without_members('probe_rescale_direction', "    _require_probe_data(y, tuple(n + 1 for n in order), "
                              "name, 'y')\n    lengths"),
    rescaling_without_members('apply_rescale_direction', "    _require_one_array(y, 'apply', name, 'y')\n"
                              "    _read_jet_axes(y, tuple(n + 1 for n in order), 0, 0, name, 'y')\n    lengths"),
    rescaling_without_members('probe_rescale_coordinates', "    _require_probe_data(y, tuple(n + 1 for n in order), "
                              "name, 'y')\n    _require_ragged(scales"),
    rescaling_without_members('apply_rescale_coordinates', "    _require_one_array(y, 'apply', name, 'y')\n"
                              "    _read_jet_axes(y, tuple(n + 1 for n in order), 0, 0, name, 'y')\n"
                              "    _require_ragged(scales"),
    ('F5c _require_sample_members without the number check', JE,
     [('        if np.ndim(w_PWo) == 0:\n            raise ValueError(\'%s: sample (mode %d) has shape (); an input jet '
       'has at least one axis, its mode edge last\'\n                             % (name, i))\n\n\ndef '
       '_require_probe_data(', '\n\ndef _require_probe_data(')], F5T),
    ('F6a _require_ragged_engine_sample without the member check', SV, [(F6_CHECK, '')], F6T),
    ('F6b the member check in _check_stacks instead (the oracle\'s own sums must still refuse)', SV,
     [(F6_CHECK, ''),
      ('    C, W, m = setting.C, setting.W, len(setting.order)\n    uniform = setting.masks is not None\n',
       '    C, W, m = setting.C, setting.W, len(setting.order)\n    uniform = setting.masks is not None\n'
       "    if not uniform and setting.kind != 'entries':\n"
       '        for i, w in enumerate(sample):\n'
       '            if not packing._is_member(w):\n'
       "                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'\n"
       '                                % (i, type(w).__name__))\n')], F6T),
    ('E7 the old words', SV,
     [("                               'the held %s has no mode axis; a PackedVectors holds a per-mode object' % where))",
       "                               'an apply or entries c has no mode axis: its .array is not one either'))")], E7T),
    ('E8 the fix without the widths', SV,
     [("                               'ufv_conversions.t3variations_to_ut3variations(variations, N=%(N)d, nD=%(nD)d, '\n"
       "                               'nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) converts ragged variations at this frame\\'s widths'\n"
       '                               % widths),',
       "                               'ufv_conversions.t3variations_to_ut3variations converts ragged variations'),")],
     E89T),
    ('E9 the fix without the widths', SV,
     [("                               'and ut3_conversions.t3_to_ut3(direction, N=%(N)d, n=%(nD)d, r=%(rL)d) converts a '\n"
       "                               \"ragged one at this frame's widths\" % widths)):",
       "                               'and ut3_conversions.t3_to_ut3 converts a ragged one')):")], E89T),
    ('E8b the fix with rL and rR read the other way', SV,
     [("rL=np.shape(frame[2 if manifold else 1])[-3], rR=np.shape(frame[3 if manifold else 1])[-3])",
       "rL=np.shape(frame[3 if manifold else 1])[-3], rR=np.shape(frame[2 if manifold else 1])[-3])")], E89T),
    ('S4 C3 the old end', JE,
     [("                        '(its .unpack() is the ragged form)' % (name, what))",
       "                        '(its .unpack() is the ragged form, its .array the packed one)' % (name, what))")], CT),
    ('S4 C4c the old end', JE,
     [("                            '.array is the packed array, whose padding must be finite: this function holds no "
       "masks)'\n                            % (name, what))",
       "                            '.array is the packed array)' % (name, what))")], CT),
    ('S4 C8 the old end', JE,
     [("                            'PackedVectors (its .unpack() is the ragged form)'",
       "                            'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'")], CT),
    ('W1 the reader\'s two TT widths swapped (decision 153)', SV,
     [('        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),\n'
       '                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),',
       '        sizes = dict(rL=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),\n'
       '                     rR=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),')],
     [CARRIED + 'test_unequal_padded_bond_widths']),
    ('W2 _masked without dtype=bool', SV,
     [('        mask = np.asarray(masks[family], dtype=bool)     # host bool, for the AND',
       '        mask = np.asarray(masks[family])     # host bool, for the AND')],
     [CARRIED + 'test_float_0_1_masks_are_the_boolean_masks']),
]

if __name__ == '__main__':
    for label, rel, edits, tests in MUTANTS:
        if ONLY and label.split()[0] not in ONLY:
            continue
        path = ROOT / rel
        text = path.read_text()
        mutated = text
        for old, new in edits:
            assert mutated.count(old) == 1, (label, mutated.count(old), old[:80])
            mutated = mutated.replace(old, new)
        try:
            path.write_text(mutated)
            run = subprocess.run([PYTHON, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'] + tests,
                                 cwd=ROOT, env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin',
                                                'PYTHONDONTWRITEBYTECODE': '1'},
                                 capture_output=True, text=True)
        finally:
            path.write_text(text)
        last = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-200:]
        verdict = ('SURVIVED' if run.returncode == 0 else 'KILLED' if 'failed' in last else 'ERROR')
        print('%-90s %s   (%s)' % (label, verdict, last), flush=True)
    # the unmutated tree, the same tests: all pass
    tests = sorted({t for _, _, _, ts in MUTANTS for t in ts})
    run = subprocess.run([PYTHON, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'] + tests, cwd=ROOT,
                         env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'},
                         capture_output=True, text=True)
    print('%-90s %s   (%s)' % ('(none: the unmutated tree)', 'PASS' if run.returncode == 0 else 'FAIL',
                               run.stdout.strip().splitlines()[-1]), flush=True)
