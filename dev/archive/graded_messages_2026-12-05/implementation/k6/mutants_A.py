#!/usr/bin/env python3
"""K6 part A's mutants (K6_DESIGN_NOTE.md §5.3: M1 to M7, M12, M15, M16, M18, M19), in the form of
``k5/mutants_R.py``: each is applied to TREE in place (a scratch tree with part A's steps A1 to A4_tests), the named
tests run, the file restored.

    python3 -B mutants_A.py TREE PYTHON [NAME ...]

A mutant is KILLED only when a test fails (a FAILED node or a SUBFAILED subtest: pytest's summary says "failed"); a
non-zero exit with no failure is ERROR (a broken mutant), not a kill. Prints one line per mutant.
"""
import pathlib
import subprocess
import sys

ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
JE, DP, FI = 't3toolbox/backend/jets.py', 't3toolbox/backend/data_preparation.py', 't3toolbox/fitting.py'
CONVERTERS = 'tests/test_jets.py::TestTheKindFirstConverters::'
VALUES = 'tests/test_data_preparation.py::TestTheKindFirstFunctions::'
TABLE = 'tests/test_data_preparation.py::TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix'

MUTANTS = [   # (name, file, old, new, tests)
    ('M1 probe_derivatives_to_taylor reads the container only', JE,
     "    _require_probe_data(jets, tuple(n + 1 for n in order), 'probe_derivatives_to_taylor', 'jets')",
     "    _require_ragged(jets, 'probe_derivatives_to_taylor', 'jets')",
     [CONVERTERS + 'test_the_refusals']),
    ('M2 _require_one_array lets a PackedVectors through', JE,
     '    if isinstance(value, (tuple, list)) or _is_packed_vectors(value):',
     '    if isinstance(value, (tuple, list)):',
     [CONVERTERS + 'test_the_refusals']),
    ('M2b (the same, against the module table)', JE,
     '    if isinstance(value, (tuple, list)) or _is_packed_vectors(value):',
     '    if isinstance(value, (tuple, list)):',
     [TABLE]),
    ('M3 apply_rescale_coordinates divides y (the probe body)', DP,
     '    return tuple(_scaled(w_PWo, s_o, xnp) for w_PWo, s_o in zip(sample, scales)), y',
     '    return (tuple(_scaled(w_PWo, s_o, xnp) for w_PWo, s_o in zip(sample, scales)),\n'
     '            tuple(_scaled(y_FXo, s_o, xnp, divide=True) for y_FXo, s_o in zip(y, scales)))',
     [VALUES + 'test_the_rescaled_coordinates_give_the_data_of_the_tensor_in_the_new_coordinates']),
    ('M4 probe_rescale_coordinates multiplies y', DP,
     '            tuple(_scaled(y_FXo, s_o, xnp, divide=True) for y_FXo, s_o in zip(y, scales)))',
     '            tuple(_scaled(y_FXo, s_o, xnp, divide=False) for y_FXo, s_o in zip(y, scales)))',
     [VALUES + 'test_the_rescaled_coordinates_give_the_data_of_the_tensor_in_the_new_coordinates']),
    ('M5 probe_taylor_to_derivatives divides', JE,
     '    return tuple(_factorial_scaled(jet_FX, order, False, xnp) for jet_FX in jets)',
     '    return tuple(_factorial_scaled(jet_FX, order, True, xnp) for jet_FX in jets)',
     [CONVERTERS + 'test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables']),
    ('M6 entries_data_block_norms keeps one leading axis', DP,
     '    return _block_norms_F(y, 0, xnp)',
     '    return _block_norms_F(y, 1, xnp)',
     [VALUES + 'test_the_block_norms_are_the_norms_of_the_blocks_in_the_block_shape']),
    ('M7 probe_data_block_norms reduces the jet axes too', DP,
     '    return xnp.stack([_block_norms_F(y_FXo, len(order), xnp) for y_FXo in y])',
     '    return xnp.stack([_block_norms_F(y_FXo, 0, xnp) for y_FXo in y])',
     [VALUES + 'test_the_block_norms_are_the_norms_of_the_blocks_in_the_block_shape']),
    ('M12 the frontend probe face reads the widths before the sample\'s form', FI,
     "    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it\n"
     "    widths = tuple(np.shape(w_PWo)[-1] for w_PWo in sample)\n",
     "    widths = tuple(np.shape(w_PWo)[-1] for w_PWo in sample)\n"
     "    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it\n",
     [TABLE]),
    ('M12b the frontend apply face reads the widths before the sample\'s form', FI,
     "    backend_jets._require_ragged(sample, name, 'sample')               # the form first: the widths are read off it\n"
     "    backend_preparation.check_coordinate_scales(",
     "    backend_preparation.check_coordinate_scales(",
     [TABLE]),
    ('M15 _read_lengths takes the lengths in reverse order', DP,
     '        return [length[j] for j in range(m)]',
     '        return [length[m - 1 - j] for j in range(m)]',
     [VALUES + 'test_the_rescaled_direction_gives_the_data_of_the_same_tensor']),
    ('M16 the frontend probe face calls the backend apply face', FI,
     '    return backend_preparation.probe_rescale_coordinates(order, sample, y, scales)',
     '    return backend_preparation.apply_rescale_coordinates(order, sample, y, scales)',
     [VALUES + 'test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays']),
    ('M18 probe_rescale_coordinates without its count check', DP,
     "    _require_same_count(name, (('sample', sample), ('y', y), ('scales', scales)))   # paired mode by mode",
     '    pass',
     [VALUES + 'test_the_counts_of_the_per_mode_arguments_paired_by_index']),
    ('M19 the frontend probe face without its widths of y', FI,
     '        if tuple(np.shape(y_FXo)[-1:]) != (N,):',
     '        if False:',
     [VALUES + 'test_the_counts_of_the_per_mode_arguments_paired_by_index']),
]

if __name__ == '__main__':
    for label, rel, old, new, tests in MUTANTS:
        if ONLY and label.split()[0] not in ONLY:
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
        print('%-75s %s   (%s)' % (label, verdict, last), flush=True)
