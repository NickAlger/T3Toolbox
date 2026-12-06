#!/usr/bin/env python3
"""K3, second reviewer: mutants of the library's entries path, for part T (the tests converted on the unchanged
library) and, refitted, for part A. Each mutant is run on a tree's tests; the kill sets of two trees (the base's tests
and part T's, on the same library) are compared node by node: a node that killed a mutant with the base's tests and
does not with part T's lost its bite in the conversion.

    python3 r2_mutants.py nodes WITNESS_PREFIX > NODES.txt          # the entries population, from r2_witness records
    python3 r2_mutants.py run TREE SCRATCH --nodes NODES.txt [--only T1,T7] [-n 2]
        -> SCRATCH/<tree name>/<mutant>.json : {junit node: 'pass'|'fail'}; the clean run first
    python3 r2_mutants.py compare SCRATCH/base SCRATCH/partT
    python3 r2_mutants.py check TREE                                 # every patch text occurs exactly once

Most mutants reverse the SAMPLE order (the last W axis) in one place of the entries path: they survive a test whose
index has W = () or a symmetric content, so they are the ones a conversion that shrinks W, drops a case or rebuilds
the index otherwise would stop killing. The rest are the first reviewer's shared mutants (k3_mutants.py, M1 to M6).
A tree is copied (t3toolbox/, tests/, pyproject.toml), never edited; run with -B and PYTHONDONTWRITEBYTECODE.
"""
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

PY = sys.executable
REV = '(lambda a: a[..., ::-1] if getattr(a, "ndim", 0) else a)'     # reverse the last W axis; W = () untouched

MUTANTS = {
    'T1': ('t3toolbox/backend/sampling_variables.py',
           "    values.update({name: xnp.asarray(inputs[name]) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})",
           "    values.update({name: %s(xnp.asarray(inputs[name])) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})"
           % REV,
           'the engine reads the index with its samples reversed (ragged and uniform)'),
    'T2': ('t3toolbox/backend/entries.py',
           "    z_CW = T[(Ellipsis,) + tuple(index[ii] for ii in range(d))]",
           "    z_CW = T[(Ellipsis,) + tuple(%s(index[ii]) for ii in range(d))]" % REV,
           'dense_entries reads its samples reversed'),
    'T3': ('t3toolbox/backend/sampling_definitions.py',
           "        ww = [xnp.eye(D[i].shape[1], dtype=D[i].dtype)[index[i]] for i in range(d)]",
           "        ww = [xnp.eye(D[i].shape[1], dtype=D[i].dtype)[%s(index[i])] for i in range(d)]" % REV,
           'the dense reference reads its samples reversed'),
    'T4': ('t3toolbox/backend/entries.py',
           "    ww = tuple(xnp.eye(N)[index[i]] for i, N in enumerate(shape))",
           "    ww = tuple(xnp.eye(N)[%s(index[i])] for i, N in enumerate(shape))" % REV,
           'the entries ambient transpose reads its samples reversed'),
    'T5': ('t3toolbox/backend/jets.py',
           "        index_i = xnp.where(index[i] < 0, index[i] + N, index[i])",
           "        index_i = %s(xnp.where(index[i] < 0, index[i] + N, index[i]))" % REV,
           'index_to_one_hot reverses the samples'),
    'T6': ('t3toolbox/backend/sampling_definitions.py',
           "        ww = [xnp.eye(D[i].shape[1], dtype=D[i].dtype)[index[i]] for i in range(d)]",
           "        ww = [xnp.eye(D[i].shape[1], dtype=D[i].dtype)[index[(i + 1) % d] % D[i].shape[1]] for i in range(d)]",
           "the dense reference reads the next mode's coordinates"),
    'M1': ('t3toolbox/backend/sampling_steps.py',
           "    taken = B_Cio[..., index_W]                                     # [K]+C+(n,)+W\n"
           "    return xnp.moveaxis(taken, tuple(range(taken.ndim - n_W, taken.ndim)), tuple(range(n_W)))\n\n\n"
           "def w_one_hot_step(",
           "    taken = B_Cio[..., (index_W + 1) % np.shape(B_Cio)[-1]]       # MUTANT M1\n"
           "    return xnp.moveaxis(taken, tuple(range(taken.ndim - n_W, taken.ndim)), tuple(range(n_W)))\n\n\n"
           "def w_one_hot_step(",
           'the engine gather reads the next column'),
    'M2': ('t3toolbox/backend/sampling_steps.py',
           "        np.add.at(out_N, np.asarray(index_W), eta_WKCi)",
           "        out_N[np.asarray(index_W)] += eta_WKCi",
           'the numpy scatter keeps one of duplicate indices'),
    'M3': ('t3toolbox/backend/jets.py',
           "        index_i = xnp.where(index[i] < 0, index[i] + N, index[i])",
           "        index_i = index[i]",
           'index_to_one_hot does not wrap a negative index'),
    'M4': ('t3toolbox/backend/fitting.py',
           "    return xnp.take(arr.reshape(sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx, axis=w_start)",
           "    return xnp.take(arr.reshape(sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx[::-1], axis=w_start)",
           "the batch's gather draws in reverse order"),
    'M6': ('t3toolbox/backend/sampling_steps.py',
           "        out_N = out_N.at[index_W].add(eta_WKCi)",
           "        out_N = out_N.at[index_W].set(eta_WKCi)",
           'the jax scatter keeps one of duplicate indices'),
}


def copy_tree(tree, work):
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    for d in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(tree, d), os.path.join(work, d),
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for extra in ('pyproject.toml', 'pytest.ini', 'setup.cfg', 'conftest.py'):
        if os.path.exists(os.path.join(tree, extra)):
            shutil.copy(os.path.join(tree, extra), work)


def apply(work, patch):
    rel, old, new, _ = patch
    path = os.path.join(work, rel)
    text = open(path, encoding='utf-8').read()
    if text.count(old) != 1:
        return 'NOT-APPLICABLE (%d occurrences)' % text.count(old)
    open(path, 'w', encoding='utf-8').write(text.replace(old, new))
    return None


def run_one(tree, scratch, patch, nodes, n):
    work = os.path.join(scratch, 'work')
    copy_tree(tree, work)
    if patch is not None:
        bad = apply(work, patch)
        if bad:
            shutil.rmtree(work)
            return bad
    xml = os.path.join(scratch, 'junit.xml')
    if os.path.exists(xml):
        os.remove(xml)
    cmd = [PY, '-B', '-m', 'pytest'] + nodes + ['-q', '-p', 'no:cacheprovider', '--junitxml', xml]
    if n and n != '0':
        cmd += ['-n', str(n)]
    env = dict(os.environ, PYTHONPATH=work, PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    if os.path.exists(xml):
        for case in ET.parse(xml).getroot().iter('testcase'):
            node = '%s::%s' % (case.get('classname'), case.get('name'))
            out[node] = 'fail' if (case.find('failure') is not None or case.find('error') is not None) else 'pass'
    shutil.rmtree(work)
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    args = sys.argv[2:]
    if cmd == 'nodes':
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import r2_witness
        rows = r2_witness._load(args[0])
        for node, r in sorted(rows.items()):
            if any(kind == 'entries' or site in ('index_to_one_hot', 'dense_entries', 'ambient', 'reference')
                   for site, kind, *_ in r['forms']):
                print(node)
    elif cmd == 'check':
        for name, patch in MUTANTS.items():
            text = open(os.path.join(args[0], patch[0]), encoding='utf-8').read()
            print(name, text.count(patch[1]), patch[3])
    elif cmd == 'run':
        tree, scratch = args[0], args[1]
        nodes = [l.strip() for l in open(args[args.index('--nodes') + 1]) if l.strip()]
        only = args[args.index('--only') + 1].split(',') if '--only' in args else list(MUTANTS)
        n = args[args.index('-n') + 1] if '-n' in args else '2'
        out_dir = os.path.join(scratch, os.path.basename(os.path.normpath(tree)))
        os.makedirs(out_dir, exist_ok=True)
        clean = run_one(tree, scratch, None, nodes, n)
        json.dump(clean, open(os.path.join(out_dir, 'clean.json'), 'w'), indent=0)
        print('clean: %d nodes, %d red' % (len(clean), sum(v == 'fail' for v in clean.values())), flush=True)
        for m in only:
            res = run_one(tree, scratch, MUTANTS[m], nodes, n)
            json.dump(res, open(os.path.join(out_dir, m + '.json'), 'w'), indent=0)
            if isinstance(res, str):
                print(m, res, flush=True)
                continue
            killed = [k for k, v in res.items() if v == 'fail' and clean.get(k) != 'fail']
            print('%s (%s): killed by %d nodes%s' % (m, MUTANTS[m][3], len(killed), '' if killed else '  SURVIVES'),
                  flush=True)
    elif cmd == 'compare':
        a_dir, b_dir = args[0], args[1]
        lost = 0
        for f in sorted(os.listdir(a_dir)):
            if not f.endswith('.json') or f == 'clean.json':
                continue
            a = json.load(open(os.path.join(a_dir, f)))
            b = json.load(open(os.path.join(b_dir, f))) if os.path.exists(os.path.join(b_dir, f)) else {}
            if not isinstance(a, dict) or not isinstance(b, dict):
                print(f, 'not comparable')
                continue
            ka = {k for k, v in a.items() if v == 'fail'}
            kb = {k for k, v in b.items() if v == 'fail'}
            gone = sorted(ka - kb)
            print('%s: killed by %d nodes before, %d after; %d lost, %d gained'
                  % (f[:-5], len(ka), len(kb), len(gone), len(kb - ka)))
            for node in gone:
                print('   LOST', node, '(after: %s)' % b.get(node, 'absent'))
            lost += len(gone)
        print('RESULT:', 'PASS' if not lost else 'REVIEW (%d lost kills)' % lost)
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
