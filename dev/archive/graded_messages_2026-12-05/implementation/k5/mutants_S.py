#!/usr/bin/env python3
"""K5 part S's mutants (the note's §5.3 M1 to M9, M12; and, after the coordinator's point of 2026-12-03, each input's
entry selection dropped alone): each is applied to TREE in place, the named tests run, the file restored.

    python3 -B mutants_S.py TREE PYTHON [NAME ...]

A mutant is KILLED when its tests fail. Prints one line per mutant.
"""
import pathlib
import subprocess
import sys

ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
ONLY = set(sys.argv[3:])
SV, ST, DP = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py',
              't3toolbox/backend/data_preparation.py')
SU = 'tests/test_sampling_uniform.py'
ALONE = SU + '::TestJunkIsNeverRead::test_each_input_alone'
ENTRY = '            if name in _UNIFORM_MASKS and inputs[name] is not None:  # None is ones; the block weight has no edge (no'

MUTANTS = [   # (name, file, old, new, tests)
    ('M1 _masked a product', SV, '    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))',
     '    return x * total', [ALONE, SU + '::TestEquivalence::test_the_covering_design_with_hostile_junk']),
    ('M2 the entry selection moved after the cast', SV, '''    for rule in rules:
        values[rule.name] = _run(''', '''    if uniform:
        for name in floating:
            if name in _UNIFORM_MASKS and values[name] is not None and not (name in ('y', 'full_weight') and kind != 'probe'):
                values[name] = _masked(values[name], _UNIFORM_MASKS[name], masks)
    for rule in rules:
        values[rule.name] = _run(''', [SU + '::TestTheCast']),
    ('M3 the w echo not selected', SV, '''    if name == 'w':
        return _masked(value, _UNIFORM_MASKS['w'], setting.masks)''', '''    if name == 'w':
        return value''', [SU + '::TestEquivalence::test_the_covering_design']),
    ('M4 the exit selection removed', SV,
     '        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))',
     '        out = out', [SU + '::TestEquivalence::test_the_covering_design']),
    ('M6 the zero float64', SV, '    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))',
     '    return xnp.where(total, x, np.float64(0))', [SU + '::TestTheCast']),
    ('M7 lead 0 for a packed array', ST, '        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]',
     '        return [(xnp.asarray(value), block_weight, full_weight, 1, 0)]',
     [SU + '::TestEquivalence::test_the_covering_design']),
    ('M9 a per-mode loop for a packed probe object', ST,
     '        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]',
     '''        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1, 0) for i in range(len(value))]''',
     ['tests/test_dispatch.py::TestTheProgramIsTheSameInD']),
    ('M12a unscale: the Tucker supercore not selected', DP,
     '    tucker_supercore = _selected(tucker_supercore, down[..., None] & mode_mask)',
     '    tucker_supercore = tucker_supercore', ['tests/test_data_preparation.py::TestUniformUnscaleCoordinates']),
    ('M12b unscale: the TT supercore not selected', DP,
     '    tt_supercore = _selected(tt_supercore, left[:-1, ..., None, None]',
     '    tt_supercore = (lambda a, b: a)(tt_supercore, left[:-1, ..., None, None]',
     ['tests/test_data_preparation.py::TestUniformUnscaleCoordinates']),
    ('M12c unscale: the scales not selected', DP, '    scales_dN = _selected(scales_dN, mode_mask_dN)',
     '    scales_dN = np.asarray(scales_dN) * mode_mask_dN',
     ['tests/test_data_preparation.py::TestUniformUnscaleCoordinates']),
    ('M13 held variables not selected', SV,
     '            held_values[name] = _mask_variable(name, held_values[name], setting)',
     '            held_values[name] = held_values[name]', [SU + '::TestHeld']),
    ('M14 V selected with the down mask (a wrong family)', SV,
     "    'V': (('up', None), ('N', None)), 'Vc': (('up', None), ('N', None)),",
     "    'V': (('down', None), ('N', None)), 'Vc': (('up', None), ('N', None)),",
     [SU + '::TestEquivalence::test_the_covering_design']),
    ('M8 the engine does not wrap a negative index', SV,     # the note's M8: one-hot by comparison needs the wrap
     '        return np.where(array < 0, array + sizes, array)', '        return array',
     [SU + '::TestTheIndex']),
]
for name in ('D', 'U', 'L', 'R', 'Vc', 'V', 'H', 'D_dot', 'L_dot', 'w', 'y', 'full_weight'):
    MUTANTS.append(('M5 the entry selection of %s dropped' % name, SV, ENTRY,
                    ENTRY.replace('is not None:', 'is not None and name != %r:' % name), [ALONE]))

if __name__ == '__main__':
    for label, rel, old, new, tests in MUTANTS:
        if ONLY and label.split()[0] not in ONLY:
            continue
        path = ROOT / rel
        text = path.read_text()
        assert text.count(old) == 1, (label, text.count(old))
        mutated = text.replace(old, new)
        if label.startswith('M2'):                      # and the selection before the cast removed
            assert mutated.count(ENTRY) == 1
            mutated = mutated.replace(ENTRY, ENTRY.replace('if name in', 'if False and name in'))
        try:
            path.write_text(mutated)
            run = subprocess.run([PYTHON, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests,
                                 cwd=ROOT, env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin',
                                                'PYTHONDONTWRITEBYTECODE': '1'},
                                 capture_output=True, text=True)
        finally:
            path.write_text(text)
        last = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-200:]
        # KILLED only by a failure (a FAILED node or a SUBFAILED subtest: pytest's summary says "failed"); a
        # non-zero exit with no failure (an error in collection: a broken mutant) is ERROR, not a kill
        verdict = ('SURVIVED' if run.returncode == 0 else 'KILLED' if 'failed' in last else 'ERROR')
        print('%-55s %s   (%s)' % (label, verdict, last), flush=True)
