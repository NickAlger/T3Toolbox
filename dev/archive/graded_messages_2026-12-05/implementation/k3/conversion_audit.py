#!/usr/bin/env python3
"""K3 part T's audit of the test conversion (the design's S2, §5.2 items 1 and 2).

    python3 conversion_audit.py BASE [--repo REPO] [--out FILE]

BASE: the git revision the tests are converted from (569baaa6's tests are those of every later K2/K3 commit). For
every test file that differs from BASE, per function (a test method, a helper, a module function; nested functions
belong to their enclosing one), before and after:

1. **the counts**: assertion calls (any call of an attribute named ``assert*`` or ``fail*``), ``subTest`` calls, the
   cases of every loop over a literal (``for ... in <tuple / list / dict / set display>``, and ``.items()`` of a dict
   display), and the ``assertRaises`` / ``assertRaisesRegex`` calls with their exception types and regexes. A
   decrease of a count, or a change of the raises list, is listed as DECREASE / RAISES.
2. **every changed line under a container normalization**: the calls ``tuple(``, ``list(``, ``np.stack(``,
   ``np.array(``, ``np.asarray(``, ``jnp.asarray(`` and every bracket and space are removed, so that a MADE or CALL
   change (an index made as a tuple, ``tuple(index)`` at a call) normalizes to its old line. Every changed line that
   does not is listed as UNNORMALIZED, to be read by hand (the IDIOM, EXPECT and STRING pairs).

Exit 0 when nothing is listed but UNNORMALIZED lines (which the handover reads one by one); 1 on a DECREASE or a RAISES
change. Stdlib only.
"""
import argparse
import ast
import collections
import difflib
import re
import subprocess
import sys

NORM = re.compile(r'\b(?:tuple|list|np\.stack|np\.array|np\.asarray|jnp\.asarray|jnp\.array)\(|[\[\]() ]')


def normalize(line):
    line = line.split('#', 1)[0] if not line.lstrip().startswith(('"', "'")) else line
    return NORM.sub('', line)


def literal_cases(it):
    if isinstance(it, (ast.Tuple, ast.List, ast.Set)):
        return len(it.elts)
    if isinstance(it, ast.Dict):
        return len(it.keys)
    if (isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in ('items', 'keys', 'values')
            and isinstance(it.func.value, ast.Dict)):
        return len(it.func.value.keys)
    return None


def seg(src_lines, node):
    if node is None:
        return None
    return ast.get_source_segment('\n'.join(src_lines), node) if False else ast.unparse(node)


def facts(fn):
    c = collections.Counter()
    raises = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            a = n.func.attr
            if a.startswith(('assert', 'fail')):
                c['assertions'] += 1
            if a == 'subTest':
                c['subTest'] += 1
            if a in ('assertRaises', 'assertRaisesRegex'):
                types = ast.unparse(n.args[0]) if n.args else '?'
                regex = ast.unparse(n.args[1]) if a == 'assertRaisesRegex' and len(n.args) > 1 else ''
                raises.append((types, regex))
        if isinstance(n, (ast.For, ast.comprehension)):
            k = literal_cases(n.iter)
            if k is not None:
                c['literal loop cases'] += k
    return c, sorted(raises)


def functions(src):
    tree = ast.parse(src)
    out = {}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + '.')
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + child.name] = child
    visit(tree, '')
    return out


def lines_of(src, fn):
    lines = src.split('\n')
    return lines[fn.lineno - 1:fn.end_lineno]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('--repo', default='.')
    ap.add_argument('--out')
    a = ap.parse_args()
    changed = subprocess.run(['git', '-C', a.repo, 'diff', '--name-only', a.base, '--', 'tests'],
                             capture_output=True, text=True, check=True).stdout.split()
    untracked = subprocess.run(['git', '-C', a.repo, 'ls-files', '--others', '--exclude-standard', 'tests'],
                               capture_output=True, text=True, check=True).stdout.split()
    report, bad = [], 0
    totals = collections.Counter()
    for path in sorted(set(changed) | set(untracked)):
        if not path.endswith('.py'):
            continue
        old = subprocess.run(['git', '-C', a.repo, 'show', '%s:%s' % (a.base, path)], capture_output=True,
                             text=True).stdout
        new = open('%s/%s' % (a.repo, path)).read()
        fo, fn = functions(old) if old else {}, functions(new)
        report.append('== %s' % path)
        for name in sorted(set(fo) | set(fn)):
            if name not in fn:
                report.append('  REMOVED   %s' % name)
                bad += 1
                continue
            if name not in fo:
                report.append('  ADDED     %s' % name)
                continue
            lo, ln = lines_of(old, fo[name]), lines_of(new, fn[name])
            if lo == ln:
                continue
            totals['functions changed'] += 1
            (co, ro), (cn, rn) = facts(fo[name]), facts(fn[name])
            for key in sorted(set(co) | set(cn)):
                if cn[key] < co[key]:
                    report.append('  DECREASE  %s: %s %d -> %d' % (name, key, co[key], cn[key]))
                    bad += 1
            if ro != rn:
                report.append('  RAISES    %s: %s -> %s' % (name, ro, rn))
                bad += 1
            removed = [l for l in difflib.ndiff(lo, ln) if l.startswith('- ')]
            added = [l for l in difflib.ndiff(lo, ln) if l.startswith('+ ')]
            old_norm = collections.Counter(normalize(l[2:]) for l in removed)
            for l in added:
                k = normalize(l[2:])
                if old_norm[k] > 0:
                    old_norm[k] -= 1
                    totals['lines normalized'] += 1
                else:
                    report.append('  UNNORMALIZED %s: + %s' % (name, l[2:].strip()))
                    totals['lines unnormalized'] += 1
            for k, n in old_norm.items():
                if n > 0:
                    report.append('  UNMATCHED-OLD %s: (%d) %s' % (name, n, k[:110]))
    report.append('')
    report.append('totals: %s; DECREASE/RAISES/REMOVED: %d' % (dict(totals), bad))
    text = '\n'.join(report)
    if a.out:
        open(a.out, 'w').write(text + '\n')
    print(text)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
