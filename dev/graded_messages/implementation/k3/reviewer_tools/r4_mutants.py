#!/usr/bin/env python3
"""K3, fourth reviewer: mutations of the BUILT library (part A), each run against named test files; a mutant must be
killed (some test fails) and the killers are listed by node. The mutants are found in the built text by pattern, so
the tool needs no hand-filling where the build follows the prose; a pattern that finds nothing is reported NOT-FOUND
(write that one by hand into HAND below, from the built text, and rerun).

    python3 r4_mutants.py list TREE                 # every mutant: FOUND (with the line it changes) or NOT-FOUND
    python3 r4_mutants.py run TREE SCRATCH [--only ID,ID] [-n 2]
        copies TREE's t3toolbox/, tests/, pyproject.toml to SCRATCH/tree (never edits TREE), checks the clean tree
        passes each target file, then per mutant: patch, import check (INVALID if it does not import), run the targets
        with `python -B -m pytest -q -rf -p no:cacheprovider`, record KILLED (the failing nodes) or SURVIVED, restore
        the file byte for byte (asserted by hash). Results in SCRATCH/r4_mutants.json; a summary on stdout.

The families (the review plan's §4 (c), plus the note's §5.3 and the plan's §4 where a pattern can find them):
  DROP@<site>     a call `X = packing._require_index_members(Y, P)` becomes `X = tuple(Y)`: no rule read, the
                  original members used (members of two shapes broadcast; a bool member is a mask)
  IGNORE@<site>   the same call kept as a statement and its return dropped: the rule is read, the original members
                  are used (lists of tracers under jit; a list member where an array is due)
  LATE@<func>     the count check moved after the reader: an empty index leaks the reader's own message (R0) or
                  an IndexError, not the row's words
  R1U-BOOL        `_uniform_index` accepts bool (`np.integer` or bool)
  TWIN@<face>     a face names another face's twin
  LAYOUT@<face>   a face's `_require_layout` call removed
  TAKE-PACKED     the batch's `take` reads a packed index the ragged way (its ragged branch taken for any form)
  ENGINE-FORM     the engine's ragged container check of the index removed
  REF-MEMBERS     the dense reference's member statement admits bool
Targets: each mutant's own list of test files (TARGETS below); --targets FILE,FILE overrides.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
B = 't3toolbox/backend/'
ENTRY_TESTS = ['tests/test_frontend_sampling.py', 'tests/test_sampling_variables.py', 'tests/test_sampling_entries.py',
               'tests/test_jets.py', 'tests/test_sampling_definitions.py', 'tests/test_sampling_functions.py']
BATCH_TESTS = ['tests/test_oracle_data_space.py', 'tests/test_least_squares_oracle.py', 'tests/test_fitting.py',
               'tests/backend/test_uniform_fitting.py']
JIT_TESTS = ['tests/test_dispatch.py']
TARGETS = {
    'DROP': ENTRY_TESTS + BATCH_TESTS + ['tests/test_packing.py'],
    'IGNORE': ENTRY_TESTS + BATCH_TESTS + JIT_TESTS + ['tests/test_packing.py'],
    'LATE': ENTRY_TESTS,
    'R1U-BOOL': ['tests/test_sampling_uniform.py', 'tests/test_uniform_probing.py', 'tests/test_fitting.py',
                 'tests/backend/test_uniform_fitting.py', 'tests/test_frontend_sampling.py'],
    'TWIN': ['tests/test_sampling_functions.py'],
    'LAYOUT': ['tests/test_sampling_functions.py'],
    'TAKE-PACKED': BATCH_TESTS + ['tests/test_optimizers_frontend.py', 'tests/backend/test_optimizers.py'],
    'ENGINE-FORM': ENTRY_TESTS,
    'REF-MEMBERS': ['tests/test_sampling_definitions.py'],
}
READER = re.compile(r'^(\s*)(\w+(?:\[\w+\])?)\s*=\s*(packing\.)?_require_index_members\((\w+(?:\.\w+)?),\s*(.+)\)\s*$')
HAND = []        # (id, file, old, new, targets): written from the built text where a pattern finds nothing


def read(tree, rel):
    return open(os.path.join(tree, rel), encoding='utf-8').read()


def func_of(src, lineno):
    best = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= lineno <= node.end_lineno:
            if best is None or node.lineno > best.lineno:
                best = node
    return best


def mutants(tree):
    '''[(id, rel, old_text, new_text, targets, where)]; a NOT-FOUND entry has old_text None.'''
    out = []
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(tree, 't3toolbox')) for f in fs
             if f.endswith('.py')]
    for path in sorted(files):
        rel = os.path.relpath(path, tree)
        src = read(tree, rel)
        lines = src.splitlines(keepends=True)
        for i, line in enumerate(lines):
            m = READER.match(line.rstrip('\n'))
            if not m or 'def ' in line:
                continue
            f = func_of(src, i + 1)
            site = '%s:%s' % (os.path.basename(rel)[:-3], f.name if f else '?')
            ind, target, _, arg, _ = m.groups()
            out.append(('DROP@' + site, rel, line, '%s%s = tuple(%s)\n' % (ind, target, arg), TARGETS['DROP'],
                        i + 1))
            call = line.split('=', 1)[1].strip()
            out.append(('IGNORE@' + site, rel, line, '%s%s\n%s%s = %s\n' % (ind, call, ind, target,
                        'tuple(%s)' % arg if target != arg else arg), TARGETS['IGNORE'], i + 1))
            # LATE: the nearest count check above the reader in the same function, moved below it
            if f is not None:
                body = [n for n in ast.walk(f) if isinstance(n, ast.If) and n.lineno < i + 1
                        and 'len(' in ast.get_source_segment(src, n.test)
                        and any(isinstance(s, ast.Raise) for s in n.body)]
                if body:
                    n = max(body, key=lambda n: n.lineno)
                    block = ''.join(lines[n.lineno - 1:n.end_lineno])
                    between = ''.join(lines[n.end_lineno:i])
                    if not between.strip() or len(between.splitlines()) <= 6:
                        old = block + between + line
                        new = between + line + block
                        out.append(('LATE@' + site, rel, old, new, TARGETS['LATE'], n.lineno))
        if rel.endswith('sampling_variables.py'):
            m = re.search(r'(def _uniform_index\(.*?)(np\.issubdtype\(([^,]+), np\.integer\))', src, re.S)
            if m:
                out.append(('R1U-BOOL', rel, m.group(2), '(%s or np.dtype(%s) == np.bool_)' % (m.group(2), m.group(3)),
                            TARGETS['R1U-BOOL'], src[:m.start(2)].count('\n') + 1))
            else:
                out.append(('R1U-BOOL', rel, None, None, TARGETS['R1U-BOOL'], 0))
            m = re.search(r"\n(\s*)if (?:packing\._form\(sample\) != 'ragged'|not isinstance\(sample, \(tuple, list\)\))"
                          r"[^\n]*:\n", src)
            if m:
                out.append(('ENGINE-FORM', rel, m.group(0), '\n%sif False:\n' % m.group(1), TARGETS['ENGINE-FORM'],
                            src[:m.start()].count('\n') + 2))
            else:
                out.append(('ENGINE-FORM', rel, None, None, TARGETS['ENGINE-FORM'], 0))
        if rel.endswith(('probing.py', 'apply.py', 'entries.py')) and '/backend/' in rel:
            calls = list(re.finditer(r"[^\n]*_require_layout\([^)]*?'(ut[3v]_sampling\.u\w+)'\)[^\n]*\n", src))
            if calls:
                c0 = calls[0]
                other = calls[1].group(1) if len(calls) > 1 else 'ut3_sampling.ut3_probe'
                f = func_of(src, src[:c0.start()].count('\n') + 2)
                out.append(('TWIN@%s' % (f.name if f else '?'), rel, c0.group(0), c0.group(0).replace(c0.group(1), other),
                            TARGETS['TWIN'], src[:c0.start()].count('\n') + 2))
                out.append(('LAYOUT@%s' % (f.name if f else '?'), rel, c0.group(0), '', TARGETS['LAYOUT'],
                            src[:c0.start()].count('\n') + 2))
            else:
                out.append(('TWIN@' + os.path.basename(rel), rel, None, None, TARGETS['TWIN'], 0))
        if rel.endswith('backend/fitting.py'):
            m = re.search(r'(def take\(.*?)(\n\s+if )(isinstance\(index, \(tuple, list\)\)|packing\._form\(index\) == '
                          r"'ragged'|isinstance\(self\.sample, \(tuple, list\)\))", src, re.S)
            if m:
                out.append(('TAKE-PACKED', rel, m.group(2) + m.group(3), m.group(2) + 'True', TARGETS['TAKE-PACKED'],
                            src[:m.start(2)].count('\n') + 2))
            else:
                out.append(('TAKE-PACKED', rel, None, None, TARGETS['TAKE-PACKED'], 0))
        if rel.endswith('sampling_definitions.py'):
            m = re.search(r"dtype\.kind (not )?in '(iu)'", src)
            if m:
                out.append(('REF-MEMBERS', rel, m.group(0), m.group(0).replace("'iu'", "'iub'"),
                            TARGETS['REF-MEMBERS'], src[:m.start()].count('\n') + 1))
            else:
                m = re.search(r'np\.issubdtype\(([\w.]+), np\.integer\)', src)
                out.append(('REF-MEMBERS', rel, m.group(0) if m else None,
                            '(%s or %s == np.bool_)' % (m.group(0), m.group(1)) if m else None,
                            TARGETS['REF-MEMBERS'], src[:m.start()].count('\n') + 1 if m else 0))
    for hid, rel, old, new, targets in HAND:
        out.append((hid, rel, old, new, targets, 0))
    return out


def run_targets(tree, targets, n):
    env = dict(os.environ, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE='1')
    cmd = [PY, '-B', '-m', 'pytest', '-q', '-rf', '-p', 'no:cacheprovider'] + (['-n', str(n)] if n > 1 else [])
    targets = [t for t in targets if os.path.exists(os.path.join(tree, t.split('::')[0]))]
    r = subprocess.run(cmd + targets, cwd=tree, env=env, capture_output=True, text=True)
    failed = sorted(set(re.findall(r'^FAILED (\S+)', r.stdout, re.M)))
    return r.returncode, failed, r.stdout[-600:]


def main():
    cmd, tree = sys.argv[1], os.path.abspath(sys.argv[2])
    ms = mutants(tree)
    if cmd == 'list':
        for mid, rel, old, new, targets, line in ms:
            if old is None:
                print('NOT-FOUND %-44s %s' % (mid, rel))
            else:
                n = read(tree, rel).count(old)
                print('%-9s %-44s %s:%d%s' % ('FOUND' if n == 1 else 'AMBIG%d' % n, mid, rel, line,
                                             '' if n == 1 else '  (the old text occurs %d times)' % n))
        return
    scratch = os.path.abspath(sys.argv[3])
    only = set(sys.argv[sys.argv.index('--only') + 1].split(',')) if '--only' in sys.argv else None
    n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 2
    override = sys.argv[sys.argv.index('--targets') + 1].split(',') if '--targets' in sys.argv else None
    if override:
        ms = [(mid, rel, old, new, override, line) for mid, rel, old, new, targets, line in ms]
    work = os.path.join(scratch, 'tree')
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    for part in ('t3toolbox', 'tests'):
        shutil.copytree(os.path.join(tree, part), os.path.join(work, part))
    if os.path.exists(os.path.join(tree, 'pyproject.toml')):
        shutil.copy(os.path.join(tree, 'pyproject.toml'), work)
    results, clean = {}, {}
    for mid, rel, old, new, targets, line in ms:
        if only and not any(mid == o or mid.startswith(o + '@') or mid.split('@')[0] == o for o in only):
            continue
        if old is None:
            results[mid] = {'verdict': 'NOT-FOUND'}
            print('NOT-FOUND %s' % mid)
            continue
        key = tuple(targets)
        if key not in clean:
            code, failed, tail = run_targets(work, targets, n)
            clean[key] = failed
            if code != 0:
                print('CLEAN TREE FAILS on %s: %s' % (targets, failed or tail))
        path = os.path.join(work, rel)
        orig = open(path, encoding='utf-8').read()
        h = hashlib.sha1(orig.encode()).hexdigest()
        if orig.count(old) != 1:
            results[mid] = {'verdict': 'AMBIGUOUS'}
            print('AMBIGUOUS %s' % mid)
            continue
        open(path, 'w', encoding='utf-8').write(orig.replace(old, new))
        try:
            imp = subprocess.run([PY, '-B', '-c', 'import t3toolbox, t3toolbox.backend.%s' % os.path.basename(rel)[:-3]
                                  if '/backend/' in rel else 'import t3toolbox'], cwd=work,
                                 env=dict(os.environ, PYTHONPATH=work), capture_output=True, text=True)
            if imp.returncode:
                results[mid] = {'verdict': 'INVALID', 'why': imp.stderr[-300:]}
                print('INVALID   %s: %s' % (mid, imp.stderr.strip().splitlines()[-1][:150]))
                continue
            code, failed, tail = run_targets(work, targets, n)
            new_fail = sorted(set(failed) - set(clean[key]))
            verdict = 'KILLED' if new_fail else 'SURVIVED'
            results[mid] = {'verdict': verdict, 'killers': new_fail, 'file': rel, 'line': line}
            print('%-9s %-44s %s' % (verdict, mid, '; '.join(new_fail[:4]) + (' ...' if len(new_fail) > 4 else '')))
        finally:
            open(path, 'w', encoding='utf-8').write(orig)
            assert hashlib.sha1(open(path, encoding='utf-8').read().encode()).hexdigest() == h
    json.dump(results, open(os.path.join(scratch, 'r4_mutants.json'), 'w'), indent=1, sort_keys=True)
    counts = {}
    for r in results.values():
        counts[r['verdict']] = counts.get(r['verdict'], 0) + 1
    print(counts)


if __name__ == '__main__':
    main()
