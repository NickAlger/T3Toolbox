#!/usr/bin/env python3
"""K2, second reviewer: the rule core moved verbatim. Compares `_check_against_z` in <tree>/t3toolbox/backend/packing.py
with the one in t3toolbox/backend/jets.py at <base> (a commit), header (the `def` line to the `:` that ends the
signature, comments included) and body (every line after the docstring) byte for byte; prints both docstrings' first
lines; checks that jets no longer defines it and that its callers in jets and fitting name `packing._check_against_z`.

    python3 r2_core_verbatim.py <tree> [<base>=6229d101]

Exit 1 if the header or the body differ, or a caller still names the old home.
"""
import ast
import difflib
import pathlib
import re
import subprocess
import sys

tree = pathlib.Path(sys.argv[1]).resolve()
base = sys.argv[2] if len(sys.argv) > 2 else '6229d101'
repo = pathlib.Path(__file__).resolve().parents[5]
old_src = subprocess.run(['git', '-C', str(repo), 'show', '%s:t3toolbox/backend/jets.py' % base],
                         capture_output=True, text=True, check=True).stdout
new_src = (tree / 't3toolbox' / 'backend' / 'packing.py').read_text()


def split(src, name):
    mod = ast.parse(src)
    fn = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = src.splitlines(keepends=True)
    doc = fn.body[0]
    has_doc = isinstance(doc, ast.Expr) and isinstance(getattr(doc, 'value', None), ast.Constant) \
        and isinstance(doc.value.value, str)
    header = ''.join(lines[fn.lineno - 1:(doc.lineno - 1 if has_doc else fn.body[0].lineno - 1)])
    body_start = doc.end_lineno if has_doc else fn.body[0].lineno - 1
    body = ''.join(lines[body_start:fn.end_lineno])
    docstring = doc.value.value if has_doc else ''
    return header, body, docstring


ok = True
oh, ob, od = split(old_src, '_check_against_z')
nh, nb, nd = split(new_src, '_check_against_z')
for what, a, b in (('header', oh, nh), ('body', ob, nb)):
    same = a == b
    print('%-7s %s (%d bytes)' % (what, 'IDENTICAL' if same else 'DIFFERS', len(a)))
    if not same:
        ok = False
        sys.stdout.writelines(difflib.unified_diff(a.splitlines(True), b.splitlines(True), 'base', 'tree'))
print('docstring, base:', od.strip().splitlines()[0][:110])
print('docstring, tree:', nd.strip().splitlines()[0][:110])
if 'moved verbatim' in nd or 'body unchanged' in nd:
    print('FAIL: the docstring is still the draft placeholder')
    ok = False

jets_new = (tree / 't3toolbox' / 'backend' / 'jets.py').read_text()
fit_new = (tree / 't3toolbox' / 'backend' / 'fitting.py').read_text()
if re.search(r'^def _check_against_z\(', jets_new, re.M):
    print('FAIL: jets still defines _check_against_z')
    ok = False
for name, src in (('jets', jets_new), ('fitting', fit_new)):
    bare = [m.start() for m in re.finditer(r'(?<![\w.])_check_against_z\(', src)]
    old = len(re.findall(r'jets\._check_against_z\(', src))
    new = len(re.findall(r'packing\._check_against_z\(', src))
    print('%-8s calls: packing._check_against_z %d, jets._check_against_z %d, bare %d' % (name, new, old, len(bare)))
    if old or bare or new != 1:
        ok = False
print('RESULT:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
