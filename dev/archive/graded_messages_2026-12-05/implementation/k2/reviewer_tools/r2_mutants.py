#!/usr/bin/env python3
"""K2, second reviewer: mutation runner for the built module. Each mutant is one exact text replacement (it must occur
exactly once) in a scratch copy of t3toolbox/ and tests/; the named tests then run with `python -B -m pytest -x -q`
(and, with --edges, my r2_edges.py as a second detector). A mutant is KILLED if the tests fail.

    python3 r2_mutants.py <tree> <scratch> [--edges] [--only NAME ...]

The mutant list (MUTANTS below) is written against the design's draft; at the build, check each `old` text against the
built file first (a mutant whose text is not found is reported as NOT APPLIED, never as killed or survived).
"""
import pathlib
import shutil
import subprocess
import sys

tree, scratch = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
EDGES = '--edges' in sys.argv
ONLY = sys.argv[sys.argv.index('--only') + 1:] if '--only' in sys.argv else None
PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
HERE = pathlib.Path(__file__).resolve().parent
PK = 't3toolbox/backend/packing.py'
TESTS = ['tests/test_packing.py']

# (name, file, old, new, tests): my own, beside the note's §6.3 list (which the builder runs)
MUTANTS = [
    ('numbers refused', PK, 'return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))',
     'return is_ndarray(value)', TESTS),
    ('member test dropped', PK, 'return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))',
     'return True', TESTS),
    ('any Sequence is ragged', PK, "    if isinstance(value, (tuple, list)):\n        return 'ragged'",
     "    if isinstance(value, typ.Sequence) and not isinstance(value, str):\n        return 'ragged'", TESTS),
    ('d = 0 not refused by the checkers', PK, '    if not sizes:\n', '    if False:\n', TESTS),
    ('unpack: negative size allowed', PK, 'if not 0 <= n <= N:', 'if not n <= N:', TESTS),
    ('pack: a view at d = 1', PK, '    return xnp.stack(padded)',
     '    return arrays[0][None] if len(arrays) == 1 and int(arrays[0].shape[-1]) == N and not len_P '
     'else xnp.stack(padded)', TESTS),
    ('pack: padding of ones', PK, "+ ((0, N - int(v.shape[-1])),))",
     "+ ((0, N - int(v.shape[-1])),), constant_values=1)", TESTS),
    ('index: dtype unchecked', PK, 'if not np.issubdtype(dtype, np.integer):', 'if False:', TESTS),
    ('index: members broadcast', PK, '        if shape != shapes[0]:',
     '        if len(shape) == len(shapes[0]) and np.broadcast_shapes(shape, shapes[0]) != shapes[0]:', TESTS),
    ('apply/entries: packed sample passes', PK, "    if _form(sample) == 'ragged':\n        return",
     "    if _form(sample) == 'ragged' or kind != 'probe':\n        return", TESTS),
    ('full weight: W exact', PK, "start = first if 'W' in size_one else first + len(W)",
     'start = first + len(W)', TESTS),
    ('count read off y', PK, '        d = len(sample)\n', '        d = len(value)\n', TESTS),
    ('frame_stack_shape uniform slice', 't3toolbox/backend/sampling_variables.py',
     'np.shape(frame[0])[1:-2]', 'np.shape(frame[0])[:-2]', TESTS),
    ('xcat keeps an empty side as given', 't3toolbox/backend/common.py', '    return tuple(x) + tuple(y)',
     '    if not len(x):\n        return y\n    return tuple(x) + tuple(y)', TESTS),
    ('affine_jet returns ww at m = 0', 't3toolbox/backend/jets.py', 'return ww if is_ndarray(ww) else tuple(ww)',
     'return ww', TESTS + ['tests/test_sampling_definitions.py']),
    ('core: the rank check dropped (zip truncates)', PK, '        if len(got) != len(shape) or any(',
     '        if any(', TESTS),
]


def fresh():
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for part in ('t3toolbox', 'tests'):
        shutil.copytree(tree / part, scratch / part)


results = []
for name, path, old, new, tests in MUTANTS:
    if ONLY and name not in ONLY:
        continue
    fresh()
    f = scratch / path
    text = f.read_text()
    if text.count(old) != 1:
        results.append((name, 'NOT APPLIED (found %d times)' % text.count(old)))
        continue
    f.write_text(text.replace(old, new))
    env = {'PYTHONPATH': str(scratch), 'PATH': '/usr/bin:/bin', 'HOME': str(scratch)}
    r = subprocess.run([PY, '-B', '-m', 'pytest', '-x', '-q', '-p', 'no:cacheprovider'] + tests, cwd=scratch,
                       env=env, capture_output=True, text=True)
    verdict = 'KILLED by the tests' if r.returncode else 'SURVIVED the tests'
    if EDGES:
        e = subprocess.run([PY, '-B', str(HERE / 'r2_edges.py')], cwd=scratch, env=env, capture_output=True, text=True)
        verdict += '; r2_edges %s' % ('kills it' if e.returncode else 'passes')
    results.append((name, verdict))
    print('%-40s %s' % results[-1], flush=True)
shutil.rmtree(scratch, ignore_errors=True)
print()
for name, verdict in results:
    print('%-40s %s' % (name, verdict))
