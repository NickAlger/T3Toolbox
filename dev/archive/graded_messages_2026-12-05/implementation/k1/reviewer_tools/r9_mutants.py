#!/usr/bin/env python3
"""Reviewer 9: mutants of part 4's built code, each in a fresh scratch copy (t3toolbox/ and tests/), run against my
tools and the part's tests (python -B, -n 2). The driver prints; it does not judge.

    python3 r9_mutants.py BUILT_ROOT SCRATCH [--only R1,R2] [--tools-only]
"""
import os
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
TOOLS = os.path.dirname(os.path.abspath(__file__))
F = 't3toolbox/backend/fitting.py'
MUTANTS = {
    'R1 the helper checks nothing': (F, "    if value is None:\n        return\n    start =",
                                     "    if True:\n        return\n    start ="),
    'R2 the helper does not check the block weight': (F, "    jets._read_block_weight(block, ((d,) if kind == 'probe'",
                                                      "    (lambda *a: None)(block, ((d,) if kind == 'probe'"),
    'R3 the selection is a product': (F, "    return xnp.where(mask, x, xnp.zeros((), x.dtype))",
                                      "    return x * mask"),
    'R4 take keeps the full weight ungathered': (F, "full = _take_data_space(", "full = (lambda *a: self.full_weight)("),
    'R5 _BATCH_LEAVES without the full weight': (F, "_BATCH_LEAVES = ('sample', 'y', 'block_weight', 'full_weight',",
                                                 "_BATCH_LEAVES = ('sample', 'y', 'block_weight',"),
    'R6 data_metric: the apply metric for probe': (F, "jets.probe_data_metric if self.kind == 'probe' else",
                                                   "jets.apply_data_metric if self.kind == 'probe' else"),
    'R7 f_resolution keeps the axis before C': (F, "c0 = t.ndim - edge - n_C", "c0 = t.ndim - edge - n_C - 1"),
    'R8 the ragged packed check reads packed against N_i': (F, "per_mode if ragged else packed, m if ragged else 1 + m",
                                                           "per_mode, m"),
    'R9 the uniform terms not broadcast to z': (F, "    y_z = xnp.broadcast_to(y, packed)\n", "    y_z = y\n"),
    'R10 the translation drops the k! table with no weight': ('t3toolbox/optimizers.py',
        "    y, block, _ = prepare((n,), data, w)", "    y, block, _ = prepare((n,), data, w); block = None if w is None else block"),
    'R11 shared_over leaves the full weight without C': ('tests/_fits.py',
        "y=each(fit.batch.y),\n                                                  full_weight=each(fit.batch.full_weight)))\n\n\ndef at_element",
        "y=each(fit.batch.y),\n                                                  full_weight=fit.batch.full_weight))\n\n\ndef at_element"),
}
EXTRA_TESTS = {'R10': ['tests/test_optimizers_frontend.py'], 'R11': ['tests/backend/test_curvature.py']}
TESTS = ['tests/test_oracle_data_space.py', 'tests/test_block_sums.py', 'tests/test_least_squares_oracle.py',
         'tests/test_data_metric.py', 'tests/backend/test_uniform_fitting.py', 'tests/backend/test_optimizer_display.py',
         'tests/test_type_laws.py']


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, env=dict(os.environ, PYTHONPATH=cwd, PYTHONDONTWRITEBYTECODE='1'),
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip().splitlines()[-1:] or ['']


def main():
    root, scratch = sys.argv[1], sys.argv[2]
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    for name, (path, old, new) in MUTANTS.items():
        if only and name.split()[0] not in only:
            continue
        work = os.path.join(scratch, 'mut')
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        for sub in ('t3toolbox', 'tests'):
            shutil.copytree(os.path.join(root, sub), os.path.join(work, sub),
                            ignore=shutil.ignore_patterns('__pycache__'))
        text = open(os.path.join(work, path)).read()
        if text.count(old) != 1:
            print('%-50s TEXT FOUND %d TIMES: not run' % (name, text.count(old)))
            continue
        open(os.path.join(work, path), 'w').write(text.replace(old, new))
        out = []
        for tool, args in (('r9_data_sums.py', ['--api', 'new']), ('r9_batch_methods.py', ['--no-jax'])):
            code, last = run([PY, '-B', os.path.join(TOOLS, tool)] + args, work)
            out.append('%s: %s' % (tool[3:-3], last[0][-40:]))
        if '--tools-only' not in sys.argv:
            tests = EXTRA_TESTS.get(name.split()[0], TESTS)
            code, last = run([PY, '-B', '-m', 'pytest', '-q', '-n', '2', '-p', 'no:cacheprovider'] + tests, work)
            out.append('tests: %s' % last[0][-90:])
        print('%-50s %s' % (name, ' | '.join(out)), flush=True)
    shutil.rmtree(os.path.join(scratch, 'mut'), ignore_errors=True)


if __name__ == '__main__':
    main()
