#!/usr/bin/env python3
"""K5 part R's mutants (the note's §5.3 M10 to M15; the part R closer, 2026-12-04): each is applied to TREE in place
(a tree with part R's steps R1 to R7), the named tests run, the file restored. In the form of ``mutants_S.py``.

- M10: each refusal of prose §0 deleted alone (E1 to E14, the end ``_packed_refusal_end``, S1 to S5, B1, B2, O1, O2,
  W1, F1), killed by its row in ``tests/test_ragged_sequences.py::TestTheUniformBackend``.
- M11: ``_require_layout`` removed from one twin, each of the 19 in turn, killed by ``test_T1``.
- M12: ``ut3_unscale_coordinates`` without the Tucker supercore's selection (rerun on part R's tree: R3 and R7 change
  the function).
- M13: the oracle's sums (``fitting._y_metric_y_terms``) selecting after the metric, as the design names it (the
  same numbers: killed by the warning of ``0 * inf``, item 5's oracle test); and M13b, its selection dropped.
- M16: the probe Hessian packing a ragged ``c`` itself (the build reviewer's survivor; R9's test).
- M5i, M5o: item 5's two new tests (``stepR8_item5.py``), each against a mutant it must kill.
- M14: ``frame_padded_width`` returning ``max(shape)``.
- M15: the engine's ``_check_data_space`` with ``size_one=('W', 'C')`` for ``y``.

    python3 -B mutants_R.py TREE PYTHON [NAME ...]

A mutant is KILLED only when a test fails (a FAILED node or a SUBFAILED subtest: pytest's summary says "failed"); a
non-zero exit with no failure is ERROR (a broken mutant), not a kill. Prints one line per mutant.
"""
import pathlib
import subprocess
import sys

ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
SV, PK, DP, UF, FI, US, UV = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/packing.py',
                              't3toolbox/backend/data_preparation.py', 't3toolbox/backend/uniform_fitting.py',
                              't3toolbox/backend/fitting.py', 't3toolbox/backend/ut3_sampling.py',
                              't3toolbox/backend/utv_sampling.py')
UB = 'tests/test_ragged_sequences.py::TestTheUniformBackend::'

MUTANTS = [   # (name, file, old, new, tests)
    ('M10-E1 the input jets', SV,
     "        raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array",
     "        if False: raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array",
     [UB + 'test_E1_the_input_jets']),
    ('M10-E2 the entries index', SV, "        if kind == 'entries':\n            raise TypeError('sampling_variables: on "
     "a uniform frame the entries index", "        if False:\n            raise TypeError('sampling_variables: on "
     "a uniform frame the entries index", [UB + 'test_E2_the_entries_index']),
    ('M10-E3 y', SV, "            if given is not None and packing._form(given) != 'packed':",
     "            if given is not None and packing._form(given) != 'packed' and name != 'y':",
     [UB + 'test_E3_E4_the_data_and_the_full_weight']),
    ('M10-E4 the full weight', SV, "            if given is not None and packing._form(given) != 'packed':",
     "            if given is not None and packing._form(given) != 'packed' and name != 'full_weight':",
     [UB + 'test_E3_E4_the_data_and_the_full_weight']),
    ('M10-E5 a held variable of the type of z', SV,
     "        if _per(name, kind) == 'mode' and packing._form(held[name]) != 'packed':",
     "        if False and _per(name, kind) == 'mode' and packing._form(held[name]) != 'packed':",
     [UB + 'test_E5_a_held_variable_of_the_type_of_z']),
    ('M10-E6 a held variable due as one array, a sequence', SV,
     '        if isinstance(value, (tuple, list)):            # a container where one array is due',
     '        if False:            # a container where one array is due',
     [UB + 'test_E6_E7_a_held_variable_due_as_one_array']),
    ('M10-E7 a held variable due as one array, a PackedVectors', SV,
     "        if type(value).__name__ == 'PackedVectors':     # the frontend's class, by its type's name",
     "        if False:     # the frontend's class, by its type's name",
     [UB + 'test_E6_E7_a_held_variable_due_as_one_array']),
    ('M10-E8 V, H', SV, "            if packing._form(supercore) != 'packed':",
     "            if packing._form(supercore) != 'packed' and name not in ('V', 'H'):",
     [UB + 'test_E8_E9_E10_the_directions_and_Vc']),
    ('M10-E9 D_dot, L_dot', SV, "            if packing._form(supercore) != 'packed':",
     "            if packing._form(supercore) != 'packed' and name not in ('D_dot', 'L_dot'):",
     [UB + 'test_E8_E9_E10_the_directions_and_Vc']),
    ('M10-E10 Vc', SV, "    if Vc is not None and packing._form(Vc) != 'packed':", '    if False:',
     [UB + 'test_E8_E9_E10_the_directions_and_Vc']),
    ('M10-E11 a supercore of another d or C', SV,
     '            if len(shape) != 1 + len(C) + ndim or shape[0] != setting.d or shape[1:1 + len(C)] != C:',
     '            if False:', [UB + 'test_E11_E12_E13_the_supercores_whole']),
    ('M10-E12 a direction of other core sizes', SV,
     '            if not shape or shape[0] != setting.d or shape[len(shape) - len(expected):] != expected:',
     '            if False:', [UB + 'test_E11_E12_E13_the_supercores_whole']),
    ('M10-E13 the directions K + C', SV,
     '            if len(shape) != 1 + len(K) + len(C) + core_ndim or shape[1:1 + len(K) + len(C)] != K + C:',
     '            if False:', [UB + 'test_E11_E12_E13_the_supercores_whole']),
    ('M10-E14 a packed sample of too few axes', SV, "    if kind != 'entries' and np.ndim(sample) < 2 + m:",
     '    if False:', [UB + 'test_E14_a_packed_sample_of_too_few_axes']),
    ('M10-end a PackedVectors not told its .array', PK, "    if type(value).__name__ == 'PackedVectors':\n"
     "        return '; got a PackedVectors (its .array is the packed array)'",
     "    if False:\n        return '; got a PackedVectors (its .array is the packed array)'",
     [UB + 'test_E1_the_input_jets']),
    ('M10-S1 a ragged x', DP, "    if packing._form(x[0]) != 'packed':", '    if False:',
     [UB + 'test_S1_S2_S3_ut3_unscale_coordinates']),
    ('M10-S2 ragged scales', DP, "    if packing._form(scales) != 'packed':", '    if False:',
     [UB + 'test_S1_S2_S3_ut3_unscale_coordinates']),
    ('M10-S3 scales of another shape', DP, '    if tuple(np.shape(scales)) != (d, N):', '    if False:',
     [UB + 'test_S1_S2_S3_ut3_unscale_coordinates']),
    ('M10-S4 a TT supercore not one array', DP, "    if packing._form(tt_supercore) != 'packed':", '    if False:',
     [UB + 'test_S4_S5_the_parts_of_x']),
    ('M10-S5 the parts of x of other shapes', DP, '        if got != expected:', '        if False:',
     [UB + 'test_S4_S5_the_parts_of_x']),
    ('M10-S5b a Tucker supercore of too few axes', DP, '    if len(B_shape) < 3:', '    if False:',
     [UB + 'test_S4_S5_the_parts_of_x']),
    ('M10-B1 a packed member', UF, "        if packing._form(value) != 'ragged':", '        if False:',
     [UB + 'test_B1_B2_pack_batch']),
    ('M10-B2 nothing to pack', UF, '    if not ragged:\n', '    if False:\n', [UB + 'test_B1_B2_pack_batch']),
    ('M10-O1 the oracle: a ragged y or full weight', FI,
     "        if value is not None and packing._form(value) != 'packed':     # the batch is packed once (pack_batch)",
     '        if False:', [UB + 'test_O1_O2_W1_the_oracle_and_the_batch']),
    ('M10-O2 the oracle: a ragged sample', FI,
     '                sampling_variables._require_uniform_engine_arguments(batch.kind, frame, batch.sample, batch.order)',
     '                pass', [UB + 'test_O1_O2_W1_the_oracle_and_the_batch']),
    ('M10-W1 the batch: a PackedVectors sample', FI,
     "                            % ('a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'",
     "                            % ('a PackedVectors'", [UB + 'test_O1_O2_W1_the_oracle_and_the_batch']),
    ('M10-F1 a ragged frame', SV, "    if layout != 'uniform':\n        raise TypeError('frame_padded_width:",
     "    if False:\n        raise TypeError('frame_padded_width:", [UB + 'test_F1_frame_padded_width']),
    ('M12 unscale: the Tucker supercore not selected', DP,
     '    tucker_supercore = _selected(tucker_supercore, down[..., None] & mode_mask)',
     '    tucker_supercore = tucker_supercore', ['tests/test_data_preparation.py::TestUniformUnscaleCoordinates']),
    ('M13 the oracle selecting after the metric', FI, '''    y = _selected(y, mode_sizes, xnp)                                   # then mask, by selection
    full = None if full is None else _selected(full, mode_sizes, xnp)
    y_z = xnp.broadcast_to(y, packed)
    full_z = None if full is None else xnp.broadcast_to(full, packed)
    return [y_z * jets._metric(y_z, block, full_z, None, xnp)]          # then one product''',
     '''    y_z = xnp.broadcast_to(y, packed)
    full_z = None if full is None else xnp.broadcast_to(full, packed)
    return [_selected(y_z * jets._metric(y_z, block, full_z, None, xnp), mode_sizes, xnp)]''',
     ['tests/test_oracle_data_space.py::TestTheOraclesOwnSums']),
    ('M13b the oracle not selecting', FI, '''    y = _selected(y, mode_sizes, xnp)                                   # then mask, by selection
    full = None if full is None else _selected(full, mode_sizes, xnp)''', '',
     ['tests/test_oracle_data_space.py::TestTheOraclesOwnSums']),
    ('M5i the twins with junk: _masked a product', SV,      # item 5's twins (S's M1, rerun against the new test)
     '    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))', '    return x * total',
     ['tests/test_sampling_typed.py::TestTheTwinsWithJunk']),
    ('M5o the oracle with junk: its selection dropped', FI,   # item 5's oracle (M13b, against the new test alone)
     '''    y = _selected(y, mode_sizes, xnp)                                   # then mask, by selection
    full = None if full is None else _selected(full, mode_sizes, xnp)''', '',
     ['tests/test_oracle_data_space.py::TestTheOraclesOwnSums::test_inf_and_nan_in_the_padding_reach_no_query']),
    ('M16 the probe Hessian packs a ragged c itself', US,   # the build reviewer's survivor (R9's test kills it)
     "'probing.t3_probe_corewise_hessian')\n    held = sampling_variables.HeldVariables(r=c)",
     "'probing.t3_probe_corewise_hessian')\n    held = sampling_variables.HeldVariables(r=__import__("
     "'t3toolbox.backend.packing', fromlist=['p']).pack_vectors(c, x[0].shape[-1]) if isinstance(c, (tuple, list)) "
     "else c)", [UB + 'test_each_twin_refuses_each_of_its_per_mode_arguments']),
    ('M14 frame_padded_width returning max(shape)', SV, '    return int(np.shape(frame[0])[-1])',
     '    return int(max(frame[-2]))', [UB + 'test_F1_frame_padded_width']),
    ('M15 y checked with size_one (W, C)', SV,
     "    for given, size_one, what in ((y, ('C',), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):",
     "    for given, size_one, what in ((y, ('W', 'C'), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):",
     ['tests/test_engine_data_space.py::TestTheCheck::test_other_forms_raise']),
]
TWINS = [(US, 'x', name) for name in (
    'ut3_entries', 'ut3_apply', 'ut3_probe', 'ut3_apply_corewise_tangent', 'ut3_apply_corewise_transpose',
    'ut3_entries_corewise_tangent', 'ut3_entries_corewise_transpose', 'ut3_probe_corewise_tangent',
    'ut3_probe_corewise_transpose', 'ut3_probe_corewise_hessian', 'ut3_apply_corewise_hessian',
    'ut3_entries_corewise_hessian')] + [(US, 'data', 'ut3_full_sum')] + [(UV, 'frame', name) for name in (
    'utv_probe', 'utv_apply', 'utv_entries', 'utv_probe_transpose', 'utv_apply_transpose', 'utv_entries_transpose')]
for rel, argument, name in TWINS:
    MUTANTS.append(('M11-%s no layer check' % name, rel,
                    "    sampling_variables._require_layout(%s, 'uniform', '%s'," % (argument, name),
                    "    (lambda *a: None)(%s, 'uniform', '%s'," % (argument, name),
                    [UB + 'test_T1_each_twin_refuses_a_ragged_point_or_frame']))

if __name__ == '__main__':
    for label, rel, old, new, tests in MUTANTS:
        if ONLY and label.split()[0] not in ONLY and label.split()[0].split('-')[0] not in ONLY:
            continue
        path = ROOT / rel
        text = path.read_text()
        assert text.count(old) == 1, (label, text.count(old))
        try:
            path.write_text(text.replace(old, new))
            run = subprocess.run([PYTHON, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests,
                                 cwd=ROOT, env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin',
                                                'PYTHONDONTWRITEBYTECODE': '1'},
                                 capture_output=True, text=True)
        finally:
            path.write_text(text)
        last = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-200:]
        verdict = ('SURVIVED' if run.returncode == 0 else 'KILLED' if 'failed' in last else 'ERROR')
        print('%-55s %s   (%s)' % (label, verdict, last), flush=True)
