"""Reviewer 7: mutations of K1 part 3's built text, each run against my tools and (optionally) the part's tests.

    python part3_review_mutants.py REPO SCRATCH [--tests tests/test_data_metric.py tests/test_jets.py ...] [--only P1,P3]

Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then part3_pins.py --api new and part3_refusals.py, and the given tests with -x -n 2 -q -p no:cacheprovider, all
with python -B. The driver prints each column; it does not judge (read every column: a tool may catch what the
part's tests miss, and the review asks whether the part's OWN tests catch each).

THE PATTERNS ARE WRITTEN FROM THE BUILT TEXT, at the review (the build did not exist when this file was written):
each entry below has its intent; fill `old` / `new` from `git diff` of jets.py, check that `old` occurs once. Part 2's
M8, M1, M12 (part2_review_mutants.py) are rerun against part 3's metric tests too (`--only M8,M1,M12 --tests
tests/test_data_metric.py tests/test_jets.py`), after checking their texts still occur once in `_metric`.
"""
import argparse
import os
import shutil
import subprocess

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
HERE = os.path.dirname(os.path.abspath(__file__))
JE = 't3toolbox/backend/jets.py'

# name: (path, old, new). None: to be written from the build. The intent is the name.
MUTANTS = {
    'P1 the inverse divides at the flipped slot (divide, then flip back)': (JE, None, None),
    'P2 the forward converter flips before weighing (block of the unflipped slot)': (JE, None, None),
    'P3 the probe converters accept a packed array (the single-array refusal removed)': (JE, None, None),
    'P4 probe_data_metric accepts a packed full weight with a mode axis of 1': (JE, None, None),
    'P5 prepare_* returns np.broadcast_to of the k! table (read-only; P3-4)': (JE, None, None),
    'P6 prepare_* reads mode 0\'s dtype only (P3-5)': (JE, None, None),
    'P7 the dispatch reads only r (a jax block weight beside numpy data)': (JE, None, None),
    'P8 probe_data_metric skips the check of r\'s own F (note §6.4)': (JE, None, None),
    'P9 derivative_block_weight_to_taylor divides (note §6.4)': (JE, None, None),
    'P10 the k! applied on the leading axes of a (d,)+F table (not the trailing F)': (JE, None, None),
    'P11 the inverse does not cast the dual jet first (dtype)': (JE, None, None),
    'P12 the inverse without np.errstate (a warning on a zero weight)': (JE, None, None),
    'P13 the block weight\'s tuple accepted (TypeError lost) in a metric': (JE, None, None),
    'P14 a mix of forms accepted in probe_data_metric (ragged r, packed full weight)': (JE, None, None),
    'P15 check_data: y allowed a size-1 W again': (JE, None, None),
    'P16 check_data: the modes\' C pattern not compared': (JE, None, None),
    'P17 data_metric back to its own loop with the scale cast from r_X (P3-1 bitwise kept?)': (JE, None, None),
    'P18 prepare_* with a block weight: the k! applied twice (to y\'s block and the weight)': (JE, None, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo')
    ap.add_argument('scratch')
    ap.add_argument('--tests', nargs='*', default=[])
    ap.add_argument('--only')
    a = ap.parse_args()
    for name, (path, old, new) in MUTANTS.items():
        if a.only and name.split()[0] not in a.only.split(','):
            continue
        if old is None:
            print('%-60s NOT WRITTEN (fill from the built text)' % name[:60])
            continue
        m = os.path.join(a.scratch, 'm')
        shutil.rmtree(m, ignore_errors=True)
        for d in ('t3toolbox', 'tests'):
            shutil.copytree(os.path.join(a.repo, d), os.path.join(m, d))
        p = os.path.join(m, path)
        s = open(p).read()
        assert s.count(old) == 1, (name, s.count(old))
        open(p, 'w').write(s.replace(old, new))
        env = dict(os.environ, PYTHONPATH=m + os.pathsep + HERE)
        results = []
        for tool, extra in (('part3_pins.py', ['--api', 'new']), ('part3_refusals.py', [])):
            r = subprocess.run([PY, '-B', os.path.join(HERE, tool)] + extra, env=env, cwd=a.scratch,
                               capture_output=True, text=True, timeout=1800)
            last = (r.stdout.strip().splitlines() or ['?'])[-1]
            results.append('%s: %s' % (tool.split('.')[0], last if 'checks' in last else 'ERROR ' + r.stderr[-200:]))
        if a.tests:
            r = subprocess.run([PY, '-B', '-m', 'pytest', '-x', '-n', '2', '-q', '-p', 'no:cacheprovider'] + a.tests,
                               env=env, cwd=m, capture_output=True, text=True, timeout=3600)
            last = (r.stdout.strip().splitlines() or ['?'])[-1]
            results.append('tests: %s' % last)
        print('%s\n    %s' % (name, '\n    '.join(results)))
    shutil.rmtree(os.path.join(a.scratch, 'm'), ignore_errors=True)


if __name__ == '__main__':
    main()
