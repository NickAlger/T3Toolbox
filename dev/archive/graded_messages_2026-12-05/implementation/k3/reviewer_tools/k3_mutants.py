#!/usr/bin/env python3
"""K3 reviewer: does a converted test still bite? Mutants of code that K3 does NOT change (the entries steps, the
one-hot rows, the batch's gather, the uniform index), run on the tree before K3 and on K3's tree, the kill sets
compared node by node: a node that killed a mutant before K3 and does not after has lost its bite in the conversion
(or was renamed: give --rename OLD=NEW). Plus K3's own mutants (`K3_MUTANTS`, filled from the built text at the
build review): each must die on K3's tests.

    python3 k3_mutants.py TREE SCRATCH --tests tests/a.py tests/b.py [--only M1,M3] [--set shared|k3] [-n 2]
        -> SCRATCH/<tree name>/<mutant>.json : {node: outcome}
    python3 k3_mutants.py --compare SCRATCH/base SCRATCH/k3 [--rename OLD=NEW ...]

TREE is a directory holding t3toolbox/ and tests/ (a `git archive`, or the repository: it is copied, never edited).
Each patch's text must occur exactly once in its file, or the mutant is reported NOT-APPLICABLE (refit it).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

PY = sys.executable

SHARED = {   # code K3 leaves alone: the same text on both trees
    'M1': ('t3toolbox/backend/sampling_steps.py',
           "    taken = B_Cio[..., index_W]                                     # [K]+C+(n,)+W\n"
           "    return xnp.moveaxis(taken, tuple(range(taken.ndim - n_W, taken.ndim)), tuple(range(n_W)))\n\n\n"
           "def w_one_hot_step(",
           "    taken = B_Cio[..., (index_W + 1) % np.shape(B_Cio)[-1]]       # MUTANT M1: the neighbour column\n"
           "    return xnp.moveaxis(taken, tuple(range(taken.ndim - n_W, taken.ndim)), tuple(range(n_W)))\n\n\n"
           "def w_one_hot_step(",
           'the gather reads the next column'),
    'M2': ('t3toolbox/backend/sampling_steps.py',
           "        np.add.at(out_N, np.asarray(index_W), eta_WKCi)",
           "        out_N[np.asarray(index_W)] += eta_WKCi                         # MUTANT M2: duplicates collide",
           'the scatter keeps one of duplicate indices (numpy)'),
    'M3': ('t3toolbox/backend/jets.py',
           "        index_i = xnp.where(index[i] < 0, index[i] + N, index[i])",
           "        index_i = index[i]                                              # MUTANT M3: no wrap",
           'index_to_one_hot does not wrap a negative index'),
    'M4': ('t3toolbox/backend/fitting.py',
           "    return xnp.take(arr.reshape(sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx, axis=w_start)",
           "    return xnp.take(arr.reshape(sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx[::-1], axis=w_start)",
           'the batch gather draws in reverse order (every member alike)'),
    'M5': ('t3toolbox/backend/sampling_variables.py',
           "    return np.where(array < 0, array + sizes, array)",
           "    return np.where(array < 0, array + sizes + 1, array)               # MUTANT M5",
           'the uniform index wraps a negative one off by one'),
    'M6': ('t3toolbox/backend/sampling_steps.py',
           "        out_N = out_N.at[index_W].add(eta_WKCi)",
           "        out_N = out_N.at[index_W].set(eta_WKCi)                       # MUTANT M6: duplicates collide",
           'the scatter keeps one of duplicate indices (jax)'),
}
K3_MUTANTS = {   # K3's own new code: (file, old text, new text, what); filled from the built text at the review
    # e.g. 'K1': ('t3toolbox/backend/sampling_variables.py', '<the form refusal of an array index>', 'pass', ...),
    #      'K2': the members' one-W check dropped; 'K3': the bool dtype admitted; 'K4': W read off the last member;
    #      'K5': the frontend's check_index call dropped; 'K6': take draws only member 0 at indices;
    #      'K7': pack_batch's pack_index stacks on the last axis; 'K8': a uniform object let through a t3_ function
}


def run_one(tree, scratch, name, patch, tests, n):
    work = os.path.join(scratch, 'work')
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    for d in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(tree, d), os.path.join(work, d),
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for extra in ('conftest.py', 'pytest.ini', 'setup.cfg', 'pyproject.toml'):
        if os.path.exists(os.path.join(tree, extra)):
            shutil.copy(os.path.join(tree, extra), work)
    if patch is not None:
        rel, old, new, _ = patch
        path = os.path.join(work, rel)
        text = open(path, encoding='utf-8').read()
        if text.count(old) != 1:
            return 'NOT-APPLICABLE (%d occurrences)' % text.count(old)
        open(path, 'w', encoding='utf-8').write(text.replace(old, new))
    xml = os.path.join(scratch, 'junit.xml')
    cmd = [PY, '-B', '-m', 'pytest'] + tests + ['-q', '-p', 'no:cacheprovider', '--junitxml', xml]
    if n:
        cmd += ['-n', str(n)]
    env = dict(os.environ, PYTHONPATH=work, PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    for case in ET.parse(xml).getroot().iter('testcase'):
        node = '%s::%s' % (case.get('classname'), case.get('name'))
        out[node] = 'fail' if (case.find('failure') is not None or case.find('error') is not None) else 'pass'
    shutil.rmtree(work)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tree', nargs='?')
    ap.add_argument('scratch', nargs='?')
    ap.add_argument('--tests', nargs='*', default=[])
    ap.add_argument('--only', default='')
    ap.add_argument('--set', default='shared', choices=('shared', 'k3'))
    ap.add_argument('-n', default='2')
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--rename', nargs='*', default=[])
    args = ap.parse_args()
    if args.compare:
        a_dir, b_dir = args.compare
        rename = dict(r.split('=', 1) for r in args.rename)
        lost = 0
        for f in sorted(os.listdir(a_dir)):
            if not f.endswith('.json') or f == 'clean.json':
                continue
            a = json.load(open(os.path.join(a_dir, f)))
            b = json.load(open(os.path.join(b_dir, f))) if os.path.exists(os.path.join(b_dir, f)) else {}
            if not isinstance(a, dict) or not isinstance(b, dict):
                print(f, 'not comparable', a if not isinstance(a, dict) else '', b if not isinstance(b, dict) else '')
                continue
            killed_a = {rename.get(k, k) for k, v in a.items() if v == 'fail'}
            killed_b = {k for k, v in b.items() if v == 'fail'}
            gone = sorted(killed_a - killed_b)
            print('%s: killed by %d nodes before, %d after; %d lost' % (f[:-5], len(killed_a), len(killed_b),
                                                                         len(gone)))
            for node in gone:
                print('   LOST', node, '(after: %s)' % b.get(node, 'absent'))
            lost += len(gone)
        print('RESULT:', 'PASS' if not lost else 'REVIEW (%d lost kills)' % lost)
        return
    table = SHARED if args.set == 'shared' else K3_MUTANTS
    names = [m for m in table if not args.only or m in args.only.split(',')]
    out_dir = os.path.join(args.scratch, os.path.basename(os.path.normpath(args.tree)))
    os.makedirs(out_dir, exist_ok=True)
    clean = run_one(args.tree, args.scratch, 'clean', None, args.tests, args.n)
    json.dump(clean, open(os.path.join(out_dir, 'clean.json'), 'w'), indent=0)
    red = sorted(k for k, v in clean.items() if v == 'fail')
    print('clean: %d nodes, %d red%s' % (len(clean), len(red), (': ' + ', '.join(red[:5])) if red else ''))
    for m in names:
        res = run_one(args.tree, args.scratch, m, table[m], args.tests, args.n)
        json.dump(res, open(os.path.join(out_dir, m + '.json'), 'w'), indent=0)
        if isinstance(res, str):
            print('%s %s: %s' % (m, table[m][3], res))
            continue
        killed = sorted(k for k, v in res.items() if v == 'fail' and clean.get(k) != 'fail')
        print('%s %s: killed by %d nodes%s' % (m, table[m][3], len(killed), '' if killed else '  SURVIVES'))


if __name__ == '__main__':
    main()
