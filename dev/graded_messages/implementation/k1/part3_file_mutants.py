"""Run named mutants of the reviewer's driver against ONE test file only: python mut_file.py REPO SCRATCH TESTFILE M18 M20"""
import os, shutil, subprocess, sys
sys.path.insert(0, '/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k1/reviewer_tools')
import part2_review_mutants as R
repo, scratch, testfile, *names = sys.argv[1:]
for key, (path, old, new) in R.MUTANTS.items():
    if key.split()[0] not in names:
        continue
    m = os.path.join(scratch, 'm'); shutil.rmtree(m, ignore_errors=True); os.makedirs(m)
    for d in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(repo, d), os.path.join(m, d), ignore=shutil.ignore_patterns('__pycache__'))
    p = os.path.join(m, path); text = open(p).read(); assert text.count(old) == 1, key
    open(p, 'w').write(text.replace(old, new))
    r = subprocess.run([R.PY, '-B', '-m', 'pytest', testfile, '-x', '-q', '-n', '2', '-p', 'no:cacheprovider'], cwd=m,
                       env=dict(os.environ, PYTHONPATH=m), capture_output=True, text=True)
    print(key, 'CAUGHT' if r.returncode else 'SURVIVED', r.stdout.strip().splitlines()[-1])
    shutil.rmtree(m)
