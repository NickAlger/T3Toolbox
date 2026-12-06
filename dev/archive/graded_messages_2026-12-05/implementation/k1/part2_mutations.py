#!/usr/bin/env python3
"""Part 2's mutation pass (the note's section 6.4, part 2's rows, and the orchestrator's additions: right alignment
where sizes coincide, a full weight's size-1 W read as exact; plus a few of my own): each mutation applied alone to a
scratch copy of `t3toolbox/` and `tests/`, the named tests run there with `python -B`; a mutation is caught when they
fail. The copy is restored after each mutation.

    python3 part2_mutations.py SCRATCH_DIR [LABEL_PART]   # SCRATCH_DIR: an empty folder; LABEL_PART: only those
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
PY = sys.executable
EDS = 'tests/test_engine_data_space.py::'
REF = EDS + 'TestAgainstTheReference'

MUTATIONS = [
    ('_metric applies the block weight unsquared',
     't3toolbox/backend/jets.py',
     "        squared = xnp.reshape(block_X * block_X, block_X.shape + (1,) * (r_X.ndim - block_X.ndim))",
     "        squared = xnp.reshape(block_X, block_X.shape + (1,) * (r_X.ndim - block_X.ndim))",
     [REF]),
    ('the block row right-aligned (on the coinciding problem, every size 3, it runs and is wrong by value)',
     't3toolbox/backend/jets.py',
     "        squared = xnp.reshape(block_X * block_X, block_X.shape + (1,) * (r_X.ndim - block_X.ndim))",
     "        squared = xnp.reshape(block_X * block_X, (1,) * (r_X.ndim - block_X.ndim) + block_X.shape)",
     [REF]),
    ('_with_K skipped for the full weight',
     't3toolbox/backend/sampling_steps.py',
     "    if full_weight is None or lens.K == 0:\n        return full_weight",
     "    if True:\n        return full_weight",
     [REF]),
    ('y allowed a size-1 W',
     't3toolbox/backend/sampling_variables.py',
     "    loose = tuple(range(first, first + len(setting.C)))             # the C axes: 1 or C's size",
     "    loose = tuple(range(first - len(setting.W), first + len(setting.C)))",
     [EDS + 'TestTheCheck::test_other_forms_raise']),
    ('a full weight\'s size-1 W read as exact',
     't3toolbox/backend/sampling_variables.py',
     "    loose = tuple(range(first, first + len(setting.W) + len(setting.C)))     # the W and C axes: 1 or their size",
     "    loose = tuple(range(first + len(setting.W), first + len(setting.W) + len(setting.C)))",
     [EDS + 'TestTheCheck::test_other_forms_raise', REF]),
    ('the full weight not masked on the uniform layer',
     't3toolbox/backend/sampling_variables.py',
     "            if name == 'full_weight' and values[name] is None:",
     "            if name == 'full_weight':",
     [EDS + 'TestTheUniformEdgeOfOne']),
    ('the block weight applied after the flip in w_tilde_step',
     't3toolbox/backend/sampling_steps.py',
     "    seed = [jets._flipped(jets._metric(array, block, full, None, xnp), lens.P)",
     "    seed = [jets._metric(jets._flipped(jets._metric(array, None, full, None, xnp), lens.P), block, None, None, xnp)",
     [REF]),
    ('the modes of a probe full weight not compared',
     't3toolbox/backend/sampling_variables.py',
     "        if pattern != patterns[0]:\n            raise ValueError('sampling_variables: the d arrays of a probe full weight",
     "        if False:\n            raise ValueError('sampling_variables: the d arrays of a probe full weight",
     [EDS + 'TestTheCheck::test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge',
      EDS + 'TestTheUniformEdgeOfOne::test_modes_with_different_size_1_axes']),
    ('the block weight\'s shape not checked',
     't3toolbox/backend/sampling_variables.py',
     "    got = tuple(np.shape(block_weight))",
     "    got = expected",
     [EDS + 'TestTheCheck::test_the_block_weight_has_the_block_shape_exactly']),
    ('the block weight not counted for the dtype (nor cast by the engine)',
     't3toolbox/backend/sampling_variables.py',
     "    floating = (read & set(inputs)) - _INTEGER_ARGUMENTS   # the integer index is neither counted nor cast",
     "    floating = (read & set(inputs)) - _INTEGER_ARGUMENTS - {'block_weight'}",
     ['tests/test_sampling_variables.py::TestResultDtype::test_float32_anywhere_read_gives_float32']),
    ('every mode reads the block row of mode 0',
     't3toolbox/backend/sampling_steps.py',
     "        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],",
     "        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[0],",
     [EDS + 'TestAZeroBlockDeletesTheBlock', REF]),
]

def run(copy, tests):
    env = dict(os.environ, PYTHONPATH=copy)
    p = subprocess.run([PY, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests, cwd=copy, env=env,
                       capture_output=True, text=True)
    return p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]


def main():
    scratch = os.path.abspath(sys.argv[1])
    copy = os.path.join(scratch, 'tree')
    if os.path.exists(copy):
        shutil.rmtree(copy)
    for d in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(REPO, d), os.path.join(copy, d), ignore=shutil.ignore_patterns('__pycache__'))
    only = sys.argv[2] if len(sys.argv) > 2 else ''          # an optional substring of the labels to run
    mutations = [mu for mu in MUTATIONS if only in mu[0]]
    all_tests = sorted({t for *_, ts in mutations for t in ts})
    code, last = run(copy, all_tests)
    print('UNMUTATED: exit %d, %s' % (code, last))
    for label, path, old, new, tests in mutations:
        target = os.path.join(copy, path)
        text = open(target).read()
        assert text.count(old) == 1, (label, text.count(old))
        open(target, 'w').write(text.replace(old, new))
        code, last = run(copy, tests)
        open(target, 'w').write(text)
        print('%-8s %s -- %s' % ('CAUGHT' if code != 0 else 'SURVIVED', label, last))
    shutil.rmtree(copy)


if __name__ == '__main__':
    main()
