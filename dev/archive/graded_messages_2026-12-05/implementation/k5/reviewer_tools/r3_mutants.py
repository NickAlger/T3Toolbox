#!/usr/bin/env python3
"""K5, third reviewer (Claude), 2026-12-04: mutants of part S of my own (beside the builder's k5/mutants_S.py, M1 to
M14 and each input's entry selection dropped alone), each with the tests that should kill it. Applied to a SCRATCH copy
of the built tree in place, the named tests run (-x), the file restored. KILLED only by a failure (pytest says
"failed"); ERROR for a non-zero exit with no failure; SURVIVED.

    python3 -B r3_mutants.py TREE PYTHON [NAME ...]        (NAME: the label's first word, e.g. X1)

X* are expected kills; Q* are questions (an equivalent mutant or an unpinned repair: SURVIVED is information).
"""
import pathlib
import subprocess
import sys

SV, ST, DP = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py',
              't3toolbox/backend/data_preparation.py')
SU = 'tests/test_sampling_uniform.py'
COVER = SU + '::TestEquivalence'
HELD = SU + '::TestHeld'
DENSE = SU + '::TestAgainstTheDenseReference'
GATE = 'tests/test_dispatch.py::TestTheProgramIsTheSameInD'
UNS = 'tests/test_data_preparation.py'
ALONE = SU + '::TestJunkIsNeverRead'

MUTANTS = [   # (label, file, old, new, tests)
    ('Q1 the exit selection only for w (every other output as computed)', SV,
     '        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))',
     "        out = tuple(_mask_variable(name, value, setting) if name == 'w' else value for name, value in zip(want, out))",
     [COVER, HELD, ALONE, SU + '::TestKpAtTTSlack']),
    ('X2 U selected with the down family', SV,
     "    'U': (('left', 'lo'), ('up', None), ('right', 'hi')),",
     "    'U': (('left', 'lo'), ('down', None), ('right', 'hi')),", [COVER, ALONE]),
    ('X3 H selected with the up family', SV,
     "    'H': (('left', 'lo'), ('down', None), ('right', 'hi')),",
     "    'H': (('left', 'lo'), ('up', None), ('right', 'hi')),", [COVER, ALONE]),
    ('X4 R selected with its parts swapped (hi first)', SV,
     "    'R': (('right', 'lo'), ('down', None), ('right', 'hi')),",
     "    'R': (('right', 'hi'), ('down', None), ('right', 'lo')),", [COVER, ALONE]),
    ('X5 D_dot without the N mask', SV,
     "    'D': _TUCKER, 'D_dot': _TUCKER,", "    'D': _TUCKER, 'D_dot': (('down', None), ('N', None))[:1],",
     [COVER, ALONE]),
    ('X6 the held r not selected (the others are)', SV,
     '            held_values[name] = _mask_variable(name, held_values[name], setting)',
     "            held_values[name] = held_values[name] if name == 'r' else _mask_variable(name, held_values[name], setting)",
     [HELD, ALONE]),
    ('X7 the block table with its first and last axes swapped (a packed probe object)', ST,
     '        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]',
     '        return [(xnp.asarray(value), None if block_weight is None else xnp.swapaxes(xnp.asarray(block_weight), 0, -1), full_weight, 1, 1)]',
     [DENSE, COVER]),
    ('X8 mode 0\'s block row for every mode (a packed probe object)', ST,
     '        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]',
     '        return [(xnp.asarray(value), None if block_weight is None else xnp.broadcast_to(xnp.asarray(block_weight)[:1], np.shape(block_weight)), full_weight, 1, 1)]',
     [DENSE, COVER]),
    ('X9 w_tilde flips the mode axis too', ST,
     '    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]',
     '    seed = [jets._metric(array, block, full, None, xnp)[(slice(None, None, -1),) * (lead + lens.P)]',
     [COVER, DENSE]),
    ('X10 w_tilde does not flip the jets of a packed object', ST,
     '    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]',
     '    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * (lens.P * (1 - lead))]',
     [COVER, DENSE]),
    ('X11 r_block_sumsq sums one jet axis too many (packed)', ST,
     '    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(lead + m, r_FWCo.ndim)))',
     '    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(max(lead + m - lead, 0), r_FWCo.ndim)))',
     [COVER, DENSE]),
    ('X12 _read_setting: rL and rR read off the other store', SV,
     "        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),\n                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),",
     "        sizes = dict(rL=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),\n                     rR=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),",
     [COVER, 'tests/test_sampling_variables.py']),
    ('X13 the shape reads slice by slice again (_core_shapes)', SV,
     '        return [(0, tuple(np.shape(cores))[1:])]',
     '        return [(i, tuple(np.shape(core))) for i, core in enumerate(cores)][:1]', [GATE]),
    ('X14 the data-space shapes slice by slice again', SV,
     '    return [(i, tuple(np.shape(value[i])) if ragged else tuple(np.shape(value))[1:], body + (int(edges[i]),))',
     '    return [(i, tuple(np.shape(value[i])), body + (int(edges[i]),))', [GATE]),
    ('X15 unscale: the TT supercore selected with lo and hi swapped', DP,
     '    tt_supercore = _selected(tt_supercore, left[:-1, ..., None, None] & down[..., None, :, None]\n                             & left[1:, ..., None, None, :])',
     '    tt_supercore = _selected(tt_supercore, left[1:, ..., None, None] & down[..., None, :, None]\n                             & left[:-1, ..., None, None, :])', [UNS]),
    ('X16 the one-hot w in bool, not D\'s dtype', ST,
     '        return xnp.asarray(xnp.asarray(index)[..., None] == xnp.arange(N), dtype=D.dtype)',
     '        return xnp.asarray(index)[..., None] == xnp.arange(N)', [COVER, SU + '::TestTheIndex', 'tests/test_dispatch.py']),
    ('Q17 C-2 undone: the masks not read as bool (a 0/1 float mask raises at &)', SV,
     '        mask = np.asarray(masks[family], dtype=bool)     # host bool, for the AND (a 0/1 float mask runs, as before)',
     '        mask = masks[family]', [SU, 'tests/test_uniform_probing.py', 'tests/test_sampling_variables.py']),
    ('Q18 C-3 undone: a tuple of directions read whole on the uniform layout', SV,
     '    if uniform and not isinstance(cores, (tuple, list)):', '    if uniform:',
     ['tests/test_sampling_functions.py', 'tests/test_manifold.py', 'tests/test_sampling_variables.py']),
]

if __name__ == '__main__':
    ROOT, PYTHON = pathlib.Path(sys.argv[1]), sys.argv[2]
    ONLY = set(sys.argv[3:])
    for label, rel, old, new, tests in MUTANTS:
        if ONLY and label.split()[0] not in ONLY:
            continue
        path = ROOT / rel
        text = path.read_text()
        assert text.count(old) == 1, (label, text.count(old))
        try:
            path.write_text(text.replace(old, new))
            run = subprocess.run([PYTHON, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests
                                 ,
                                 cwd=ROOT, env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin',
                                                'PYTHONDONTWRITEBYTECODE': '1', 'HOME': '/tmp'},
                                 capture_output=True, text=True)
        finally:
            path.write_text(text)
        last = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-200:]
        verdict = 'SURVIVED' if run.returncode == 0 else 'KILLED' if 'failed' in last else 'ERROR'
        print('%-80s %s   (%s)' % (label, verdict, last[:150]), flush=True)
