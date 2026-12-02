#!/usr/bin/env python3
"""K3, fifth reviewer: hand mutants of part A's build for what neither r4_mutants.py (patterns: DROP, IGNORE, LATE,
R1U-BOOL, TWIN, LAYOUT, ENGINE-FORM, REF-MEMBERS) nor the builder's k3/steps/mutants6.py (12) mutate. Each is an
exact (old, new) pair written from the built text; `list` reports FOUND (old occurs exactly once) or NOT-FOUND, so a
pair gone stale on the final build is seen before anything runs.

    python3 r5_mutants.py list TREE
    (--from-r4: run r4_mutants.py's pattern-found mutants instead of this file's, with this runner)
    python3 r5_mutants.py run TREE SCRATCH [--only ID,ID] [-n N] [--targets SEL,SEL]   (overrides every target)

`run` copies TREE's t3toolbox/, tests/, pyproject.toml to SCRATCH/tree (TREE is never edited), runs each distinct
target set on the clean copy first (a target that fails clean voids its mutants: CLEAN-RED), then per mutant: patch,
import check (INVALID), run the targets (`python -B -m pytest -q -rf -p no:cacheprovider`), KILLED with the failing
nodes or SURVIVED, the file restored and its hash asserted. Results in SCRATCH/r5_mutants.json.
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
NEW = 'tests/test_ragged_sequences.py'
SV, PK, FIT = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/packing.py',
               't3toolbox/backend/fitting.py')

MUTANTS = [
    # decision 110 (b): the frame-free reader of the mode sizes returns () again, so C1 says "0 arrays"
    ('H1-SAMPLE-SHAPE-0', 't3toolbox/tucker_tensor_train.py',
     'return tuple(np.shape(w)[-1] for w in ww) if isinstance(ww, (tuple, list)) else None',
     'return tuple(np.shape(w)[-1] for w in ww) if isinstance(ww, (tuple, list)) else ()',
     [NEW, 'tests/test_frontend_sampling.py', 'tests/test_tucker_tensor_train.py']),
    # the batch's take draws the members as given, without the reader (lists of tracers under jit; no rule read)
    ('H2-TAKE-NO-READER', FIT,
     "for member in packing._require_index_members(self.sample, 'LeastSquaresBatch: '))",
     'for member in self.sample)',
     [NEW, 'tests/test_least_squares_oracle.py', 'tests/test_oracle_data_space.py', 'tests/test_dispatch.py']),
    # decision 107: the blocks of g / JtJp / Kp worded as per-mode objects
    ('H4-BLOCKS-AS-MODE', SV,
     "_check_form('%s[%d]' % (where, i), item, shape, 'site' if per == 'blocks' else None)",
     "_check_form('%s[%d]' % (where, i), item, shape, 'mode' if per == 'blocks' else None)",
     [NEW, 'tests/test_sampling_graph.py']),
    # decision 107: a site variable worded as a bond one
    ('H4b-SITE-AS-BOND', SV,
     "_PER = {'site': 'arrays, one per core',",
     "_PER = {'site': 'arrays, one per bond (the two ends included)',",
     [NEW, 'tests/test_sampling_graph.py']),
    # A7: the dense reference accepts a probe y given as one array (reads it mode by mode)
    ('H5-REF-A7', 't3toolbox/backend/sampling_definitions.py',
     '    if not isinstance(value, (tuple, list)):\n'
     "        raise TypeError('the dense reference: %s of the probe kind is a tuple or a list of d arrays",
     '    if False:\n'
     "        raise TypeError('the dense reference: %s of the probe kind is a tuple or a list of d arrays",
     [NEW, 'tests/test_sampling_definitions.py']),
    # A8: the dense reference accepts an apply / entries y given as a tuple
    ('H5b-REF-A8', 't3toolbox/backend/sampling_definitions.py',
     '        if isinstance(value, (tuple, list)):\n'
     "            raise TypeError('the dense reference: %s of the %s kind is one array, got a %s'",
     '        if False:\n'
     "            raise TypeError('the dense reference: %s of the %s kind is one array, got a %s'",
     [NEW, 'tests/test_sampling_definitions.py']),
    # D1: the dense reference accepts a stacked frame
    ('H6-REF-D1', 't3toolbox/backend/sampling_definitions.py',
     '    if np.ndim(D[0]) != 2:\n',
     '    if False:\n',
     [NEW, 'tests/test_sampling_definitions.py']),
    # the one-hot step stacks a ragged index with numpy (fails under jit on traced members)
    ('H7-WSTEP-NPSTACK', 't3toolbox/backend/sampling_steps.py',
     'members = index if isinstance(index, (tuple, list)) else packing.unpack_index(index)',
     'members = tuple(np.stack([np.asarray(m) for m in index])) if isinstance(index, (tuple, list)) '
     'else packing.unpack_index(index)',
     [NEW, 'tests/test_dispatch.py', 'tests/test_sampling_entries.py']),
    # A2 / A3: a function with no frame accepts one packed array where d arrays go
    ('H9-PER-MODE-OFF', 't3toolbox/backend/probing.py',
     "    if packing._form(value) != 'ragged':\n        raise TypeError('%s: %s a tuple or a list of d arrays",
     "    if False:\n        raise TypeError('%s: %s a tuple or a list of d arrays",
     [NEW, 'tests/test_sampling_functions.py']),
    # A5: dense_entries without its count (an empty index meets the reader's R0; d + 1 members an IndexError)
    ('H10-DENSE-COUNT', 't3toolbox/backend/entries.py',
     '    if d == 0 or d > T.ndim:',
     '    if False:',
     [NEW, 'tests/test_sampling_entries.py']),
    # E4: the engine accepts a probe y / full weight as one array on a ragged frame
    ('H11-ENGINE-E4', SV,
     "if kind == 'probe' and given is not None and packing._form(given) != 'ragged':",
     'if False:',
     [NEW, 'tests/test_engine_data_space.py', 'tests/test_oracle_data_space.py']),
    # R1u read off np.asarray for an array too: fails (not a ValueError) on a traced index
    ('H18-R1U-ASARRAY', SV,
     'dtype = np.dtype(index.dtype) if is_ndarray(index) else np.asarray(index).dtype',
     'dtype = np.asarray(index).dtype',
     [NEW + '::TestTheUniformLayer', 'tests/test_dispatch.py']),
    # C1 (S1): check_vectors reads shape before the form (the form-first branch removed)
    ('H19-C1-SHAPE-FIRST', PK,
     "    if _form(vectors) != 'ragged':                      # the form before shape",
     "    if False:                      # the form before shape",
     [NEW, 'tests/test_packing.py', 'tests/test_frontend_sampling.py']),
    # E3: the engine's count of an index removed (an empty index meets the reader's R0 words; d + 1 members pass
    # to the reader); decision 111's helper now holds it (mutants6 covers the call in query)
    ('H20-ENGINE-COUNT', SV,
     "    if kind == 'entries' and len(sample) != d:",
     '    if False:',
     [NEW, 'tests/test_sampling_entries.py', 'tests/test_sampling_variables.py']),
]


def _read(p):
    return pathlib.Path(p).read_text()


def listing(tree):
    out = []
    for mid, rel, old, new, targets in MUTANTS:
        n = _read(os.path.join(tree, rel)).count(old)
        out.append((mid, rel, n))
        print('%-10s %-22s %s (%d)' % ('FOUND' if n == 1 else 'NOT-FOUND', mid, rel, n))
    return out


def pytest(cwd, targets, n):
    cmd = [PY, '-B', '-m', 'pytest', *targets, '-q', '-rf', '-p', 'no:cacheprovider', '-W', 'ignore']
    if n:
        cmd += ['-n', str(n)]
    r = subprocess.run(cmd, cwd=cwd, env=dict(os.environ, PYTHONPATH=cwd), capture_output=True, text=True)
    failed = sorted({next(w for w in line.split(' ') if '::' in w) for line in r.stdout.splitlines()
                     if line.startswith(('FAILED', 'SUBFAILED', 'ERROR')) and '::' in line})
    if r.returncode and not failed:
        failed = ['(no node parsed: ' + r.stdout.strip().splitlines()[-1][:80] + ')']
    return r.returncode, failed, r.stdout[-400:]


def run(tree, scratch, only, n, override=None):
    copy = os.path.join(scratch, 'tree')
    shutil.rmtree(copy, ignore_errors=True)
    for part in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(tree, part), os.path.join(copy, part),
                        ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(tree, 'pyproject.toml'), copy)
    chosen = [m if override is None else m[:4] + (override,) for m in MUTANTS if not only or m[0] in only]
    clean = {}
    for targets in {tuple(m[4]) for m in chosen}:
        rc, failed, tail = pytest(copy, list(targets), n)
        clean[targets] = rc == 0
        print('clean %-70s %s' % (','.join(targets)[:70], 'green' if rc == 0 else 'RED ' + tail), flush=True)
    results = {}
    for mid, rel, old, new, targets in chosen:
        path = os.path.join(copy, rel)
        text = _read(path)
        digest = hashlib.sha1(text.encode()).hexdigest()
        if text.count(old) != 1:
            results[mid] = ('NOT-FOUND', [])
        elif not clean[tuple(targets)]:
            results[mid] = ('CLEAN-RED', [])
        else:
            pathlib.Path(path).write_text(text.replace(old, new))
            mod = rel[:-3].replace('/', '.')
            ok = subprocess.run([PY, '-B', '-c', 'import ' + mod], cwd=copy, env=dict(os.environ, PYTHONPATH=copy),
                                capture_output=True).returncode == 0
            if not ok:
                results[mid] = ('INVALID', [])
            else:
                rc, failed, tail = pytest(copy, targets, n)
                results[mid] = ('KILLED' if rc else 'SURVIVED', failed)
            pathlib.Path(path).write_text(text)
            assert hashlib.sha1(_read(path).encode()).hexdigest() == digest
        print('%-22s %-9s %s' % (mid, results[mid][0], ' '.join(results[mid][1][:6])), flush=True)
    json.dump(results, open(os.path.join(scratch, 'r5_mutants.json'), 'w'), indent=1)


def _from_r4(tree):
    '''r4_mutants.py's pattern-found mutants, run by this runner: r4's own runner counts a kill by `^FAILED` lines
    only, and a unittest test whose subtests fail prints `SUBFAILED(...)` instead, so it reported 20 of 24 SURVIVED on
    part A's build (TWIN@t3_apply among them, which the faces test must kill).'''
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r4_mutants
    return [(mid, rel, old, new, targets) for mid, rel, old, new, targets, _ in r4_mutants.mutants(os.path.abspath(tree))
            if old is not None]


if __name__ == '__main__':
    if '--from-r4' in sys.argv:
        sys.argv.remove('--from-r4')
        MUTANTS[:] = _from_r4(sys.argv[2])
    if sys.argv[1] == 'list':
        listing(sys.argv[2])
    else:
        only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
        n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 0
        override = sys.argv[sys.argv.index('--targets') + 1].split(',') if '--targets' in sys.argv else None
        run(sys.argv[2], sys.argv[3], only, n, override)
