#!/usr/bin/env python3
"""K6 part R's mutants (K6_DESIGN_NOTE.md §5.3: M8 to M11, M13, M14, M17, M20, M21), in the form of
``k6/mutants_A.py``: each is applied to TREE in place (a scratch tree with part R's steps), the named tests run, the
file restored.

    python3 -B mutants_R.py TREE PYTHON [NAME ...]

A mutant is KILLED only when a test fails (a FAILED node or a SUBFAILED subtest: pytest's summary says "failed"); a
non-zero exit with no failure is ERROR (a broken mutant), not a kill. Prints one line per mutant.
"""
import pathlib
import subprocess
import sys

ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
JE, DP, GE, OP = ('t3toolbox/backend/jets.py', 't3toolbox/backend/data_preparation.py', 't3toolbox/backend/geometry.py',
                  't3toolbox/backend/optimizers.py')
SEAM = 'tests/backend/test_padded_start.py::'
TABLE = 'tests/test_data_preparation.py::TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix'
CARRIED = 'tests/test_jets.py::TestTheCarriedRefusals::test_every_refusal_with_its_words_and_its_fix'
SCALES = 'tests/test_data_preparation.py::TestRescaleCoordinates::'

MUTANTS = [   # (name, file, old, new, tests)
    ('M8 the ragged member returns three when timing=False', GE,
     '        centers = padded_frames._fv_padded_centers(old_centers, frame)\n'
     '        return frame, centers, movements, seconds',
     '        centers = padded_frames._fv_padded_centers(old_centers, frame)\n'
     '        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)',
     [SEAM + 'TestMemberTiming::test_four_elements_off_and_on']),
    ('M8b the uniform member returns three when timing=False', GE,
     '        centers = _ufv_padded_centers(old_centers, frame)\n        return frame, centers, movements, seconds',
     '        centers = _ufv_padded_centers(old_centers, frame)\n'
     '        return (frame, centers, movements, seconds) if timing else (frame, centers, movements)',
     [SEAM + 'TestMemberTiming::test_four_elements_off_and_on']),
    ('M9 the optimizers pass timing only when it is True', OP,
     '    out = member(x0, x_old, project, hint, use_jit=use_jit, timing=timing, **options)',
     '    out = (member(x0, x_old, project, hint, use_jit=use_jit, timing=True, **options) if timing else\n'
     '           member(x0, x_old, project, hint, use_jit=use_jit, **options))',
     [SEAM + 'TestNewtonTimingAtTheSeam::test_every_call_passes_timing']),
    ('M10 check_coordinate_scales: a ValueError for the container', DP,
     "        raise TypeError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,))%s'",
     "        raise ValueError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,))%s'",
     [TABLE]),
    ('M10b (the same, against the converted scales tests)', DP,
     "        raise TypeError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,))%s'",
     "        raise ValueError('scales must be a tuple or a list with one array per mode (len=d=%d, elm_shape=(Ni,))%s'",
     [SCALES + 'test_check_coordinate_scales_passes_good_scales_and_raises_on_each_wrong_form',
      SCALES + 'test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays']),
    ('M10c check_coordinate_scales: a ValueError for a member\'s container', DP,
     "            raise TypeError('scales[%d] is one array of shape (N_%d,) = (%d,); got a %s'",
     "            raise ValueError('scales[%d] is one array of shape (N_%d,) = (%d,); got a %s'",
     [TABLE]),
    ('M11 t3_unscale_coordinates without its container check', DP,
     "    _require_ragged(scales, 't3_unscale_coordinates', 'scales')\n", '',
     [TABLE]),
    ('M13 _probe_pairs keeps the old ragged-only words for the full weight', JE,
     "if ragged_only or _is_packed_vectors(full_weight) else '; pack both, or neither'))",
     "if _is_packed_vectors(full_weight) else '; pack both, or neither'))",
     [CARRIED]),
    ('M14 affine_jet without its PackedVectors check', JE,
     '        if _is_packed_vectors(value):\n            raise TypeError(\'affine_jet:',
     '        if False:\n            raise TypeError(\'affine_jet:',
     [CARRIED]),
    ('M17 _aligned_padded_frame returns the member\'s result unchecked', OP,
     '    if not isinstance(out, tuple) or len(out) != 4:',
     '    if False:',
     [SEAM + 'TestNewtonTimingAtTheSeam::test_the_member_s_return_is_checked']),
    ('M20 t3_unscale_coordinates without its layer check', DP,
     "    if packing._form(x[0]) != 'ragged':",
     '    if False:',
     [TABLE]),
    ('M21 _require_one_array names the twin without .unpack() for a PackedVectors', JE,
     "                           ' on its .unpack()' if _is_packed_vectors(value) else ''))",
     "                           ''))",
     [TABLE, CARRIED]),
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
