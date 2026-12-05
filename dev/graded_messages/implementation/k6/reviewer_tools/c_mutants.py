"""K6, part R's reviewer (Claude), 2026-12-04: my mutants of part R, each with the test that must kill it.

    .../python -B c_mutants.py list
    .../python -B c_mutants.py run TREE OUT_DIR [NAME ...]

`run` copies TREE's t3toolbox/ and tests/ into OUT_DIR/work (once), and for each mutant: applies its replacements (each
old text asserted to occur exactly once), runs its named test nodes single-process (`python -B -m pytest -q -x
-p no:cacheprovider`), records KILLED (a failure or an error) or SURVIVED, and restores the files. A mutant marked
`expect='survive'` is a control (its test edit removes the assertion that kills its library edit): it must SURVIVE,
which shows that the assertion the fold kept is the one that kills it.
"""
import os
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
OPT, PREP, JETS, FIT = ('t3toolbox/backend/optimizers.py', 't3toolbox/backend/data_preparation.py',
                        't3toolbox/backend/jets.py', 't3toolbox/fitting.py')
TPS, TDP, TJ = 'tests/backend/test_padded_start.py', 'tests/test_data_preparation.py', 'tests/test_jets.py'
MEMBER_CHECK = TPS + '::TestNewtonTimingAtTheSeam::test_the_member_s_return_is_checked'
EVERY_CALL = TPS + '::TestNewtonTimingAtTheSeam::test_every_call_passes_timing'
RAGGED_ONLY = TDP + '::TestTheRaggedOnlyHelpers'
COUNTS = TDP + '::TestRescaleCoordinates::test_the_counts_of_the_per_mode_arguments_paired_by_index'

MUTANTS = {
    # the member's check loosened by one length (each way)
    'C1_five_passes': ([(OPT, 'if not isinstance(out, tuple) or len(out) != 4:',
                         'if not isinstance(out, tuple) or len(out) not in (4, 5):')], [MEMBER_CHECK]),
    'C2_three_passes': ([(OPT, 'if not isinstance(out, tuple) or len(out) != 4:',
                          'if not isinstance(out, tuple) or len(out) not in (3, 4):')], [MEMBER_CHECK]),
    'C3_list_passes': ([(OPT, 'if not isinstance(out, tuple) or len(out) != 4:',
                         'if not isinstance(out, (tuple, list)) or len(out) != 4:')], [MEMBER_CHECK]),
    # timing not passed at one of the call sites (newton_cg's padded_from; the cone), or only when True
    'C4_padded_start_untimed': ([(OPT, 'batch, options, use_jit, timing)', 'batch, options, use_jit, False)')],
                                [EVERY_CALL]),
    'C5_cone_untimed': ([(OPT, 'options, use_jit, timing)\n    g = project(frame, batch)',
                          'options, use_jit, False)\n    g = project(frame, batch)')], [EVERY_CALL]),
    'C6_timing_only_when_true': ([(OPT, 'out = member(x0, x_old, project, hint, use_jit=use_jit, timing=timing, **options)',
                                   "out = member(x0, x_old, project, hint, use_jit=use_jit, "
                                   "**({'timing': True} if timing else {}), **options)")], [EVERY_CALL]),
    # a count check dropped for one pairing
    'C7_probe_coords_no_count': ([(PREP, "    _require_same_count(name, (('sample', sample), ('y', y), ('scales', scales)))",
                                   "    _require_same_count(name, (('sample', sample), ('scales', scales)))")],
                                 [COUNTS, RAGGED_ONLY]),
    'C8_apply_coords_no_count': ([(PREP, "    _require_same_count(name, (('sample', sample), ('scales', scales)))        #",
                                   "    pass        #")], [COUNTS, RAGGED_ONLY]),
    'C9_unscale_no_count': ([(PREP, "    _require_same_count('t3_unscale_coordinates', (('x[0] (the Tucker cores)', "
                                    "tucker_cores), ('scales', scales)))", '    pass')], [COUNTS, RAGGED_ONLY]),
    'C10_frontend_no_count': ([(FIT, "    backend_jets._require_same_count(name, (('sample', sample), ('y', y)))",
                                '    pass')], [COUNTS, RAGGED_ONLY]),
    # a container check dropped for one argument
    'C11_apply_coords_scales_container': ([(PREP, "    _require_ragged(scales, name, 'scales')\n    _require_same_count(name, "
                                                  "(('sample', sample), ('scales', scales)))",
                                            "    _require_same_count(name, (('sample', sample), ('scales', scales)))")],
                                          [RAGGED_ONLY]),
    'C12_unscale_scales_container': ([(PREP, "    _require_ragged(scales, 't3_unscale_coordinates', 'scales')\n", '')],
                                     [RAGGED_ONLY]),
    'C13_checker_member_container': ([(PREP, 'if isinstance(scale, (tuple, list)) or _is_packed_vectors(scale):',
                                       'if _is_packed_vectors(scale):')],
                                     [TDP + '::TestRescaleCoordinates', RAGGED_ONLY]),
    'C14_frontend_y_container': ([(FIT, "    backend_jets._require_ragged(y, name, 'y')", '    pass')],
                                 [RAGGED_ONLY]),
    # t3_unscale_coordinates' uniform refusal dropped
    'C15_unscale_uniform': ([(PREP, "    if packing._form(x[0]) != 'ragged':                 # the layer",
                              "    if False:                 # the layer")], [RAGGED_ONLY]),
    # a deleted name restored as an alias (backend, re-export, frontend)
    'C16_alias_jets': ([(JETS, '\ndef probe_derivatives_to_taylor(', '\nderivatives_to_taylor = None\n\n\n'
                                                                    'def probe_derivatives_to_taylor(')],
                       [TJ + '::TestTheModule']),
    'C17_alias_prep': ([(PREP, '\ndef probe_rescale_direction(', '\nrescale_direction = None\n\n\n'
                                                                'def probe_rescale_direction(')],
                       [TJ + '::TestTheModule', TDP + '::TestPublicNames']),
    'C18_alias_fitting': ([(FIT, '\ndef probe_rescale_coordinates(', '\nrescale_coordinates = None\n\n\n'
                                                                    'def probe_rescale_coordinates(')],
                          [TJ + '::TestFrontendReach']),
    # one folded assertion removed: the library returns a copy of the apply data; the fold's `assertIs(..., y)`
    # must kill it (L), and with those assertions removed from the test it must survive (control)
    'C19_apply_y_copied': ([(PREP, None, None)], [TDP + '::TestRescaleCoordinates']),
    'C19c_control': ([(PREP, None, None), (TDP, 'self.assertIs(y_rescaled, y)', 'pass'),
                      (TDP, 'self.assertIs(out[1], y)', 'pass')], [TDP + '::TestRescaleCoordinates'], 'survive'),
}


def apply_y_copied(text):
    """apply_rescale_coordinates returns a copy of y (the same values, a new object)."""
    start = text.index('\ndef apply_rescale_coordinates(')
    end = text.index('\ndef ', start + 5)
    body = text[start:end]
    ret = body.rindex('\n    return ')
    line_end = body.index('\n', ret + 1)
    line = body[ret:line_end]
    assert line.rstrip().endswith('y'), line
    return text[:start] + body[:ret] + line.rstrip()[:-1] + 'np.array(y)' + body[line_end:] + text[end:]


def mutate(work, edits):
    saved = {}
    for path, old, new in edits:
        full = os.path.join(work, path)
        text = open(full).read()
        saved.setdefault(path, text)                     # the original, the first time the file is edited
        if old is None:
            text = apply_y_copied(text)
        else:
            assert text.count(old) == 1, (path, old, text.count(old))
            text = text.replace(old, new)
        open(full, 'w').write(text)
    return saved


def run(tree, out, names):
    work = os.path.join(out, 'work')
    if not os.path.exists(work):
        for d in ('t3toolbox', 'tests'):
            shutil.copytree(os.path.join(tree, d), os.path.join(work, d),
                            ignore=shutil.ignore_patterns('__pycache__'))
    results = []
    for name in names or MUTANTS:
        spec = MUTANTS[name]
        edits, nodes = spec[0], spec[1]
        expect = spec[2] if len(spec) > 2 else 'kill'
        saved = mutate(work, edits)
        try:
            p = subprocess.run([PY, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + nodes, cwd=work,
                               env=dict(os.environ, PYTHONPATH=work), capture_output=True, text=True)
            verdict = 'SURVIVED' if p.returncode == 0 else ('KILLED' if p.returncode == 1 else 'ERROR(%d)' % p.returncode)
        finally:
            for path, text in saved.items():
                open(os.path.join(work, path), 'w').write(text)
        ok = (verdict == 'KILLED') if expect == 'kill' else (verdict == 'SURVIVED')
        tail = p.stdout.strip().splitlines()[-1:] if p.stdout else []
        results.append('%-4s %-36s %-9s (expected %s) %s' % ('OK' if ok else 'BAD', name, verdict, expect,
                                                            tail[0][:120] if tail else ''))
        print(results[-1], flush=True)
    open(os.path.join(out, 'mutants.txt'), 'a').write('\n'.join(results) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        for name, spec in MUTANTS.items():
            print(name, spec[1])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
