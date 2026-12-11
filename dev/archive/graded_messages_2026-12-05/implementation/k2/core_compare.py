#!/usr/bin/env python3
"""K2: the moved rule core, `_check_against_z`, compared between `jets.py` at a base commit and the new home.

    python3 core_compare.py [NEW_FILE] [--base 6229d101]

NEW_FILE defaults to `t3toolbox/backend/packing.py` of the working tree (give `k2/packing_draft.py` before the build).
The old copy is read with `git show BASE:t3toolbox/backend/jets.py`. What "verbatim" means (K2_DESIGN_NOTE.md §4):
the body (every statement after the docstring) byte for byte; the docstring replaced (not compared); the header the
same but for the `value` annotation, from `typ.Any` to its exact type, which puts `value` in a blank-line group of its
own (the maintainer's ruling on types). Prints the header lines that differ; exit 0 when the body is identical and the
header differs exactly in the expected lines.
"""
import ast
import difflib
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[4]
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
NEW = pathlib.Path(ARGS[0]) if ARGS else REPO / 't3toolbox/backend/packing.py'
BASE = sys.argv[sys.argv.index('--base') + 1] if '--base' in sys.argv else '6229d101'

EXPECTED_OLD = ["        value:     typ.Any,                 # y or the full weight: probe len=d, or one array; else one array\n"]
EXPECTED_NEW = ["\n",
                "        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight: probe len=d,\n",
                "                                                                                #   or one array; else one array\n"]


def parts(source, name='_check_against_z'):
    lines = source.splitlines(True)
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            doc = node.body[0]
            return lines[node.lineno - 1:doc.lineno - 1], lines[doc.end_lineno:node.end_lineno]
    raise SystemExit('%s not found' % name)


old_head, old_body = parts(subprocess.run(['git', 'show', '%s:t3toolbox/backend/jets.py' % BASE], cwd=REPO,
                                          capture_output=True, text=True, check=True).stdout)
new_head, new_body = parts(NEW.read_text())
body_ok = old_body == new_body
removed = [l for l in difflib.ndiff(old_head, new_head) if l.startswith('- ')]
added = [l for l in difflib.ndiff(old_head, new_head) if l.startswith('+ ')]
head_ok = sorted(l[2:] for l in removed) == sorted(EXPECTED_OLD) and sorted(l[2:] for l in added) == sorted(EXPECTED_NEW)
print('body: %s (%d lines)' % ('identical' if body_ok else 'DIFFERS', len(new_body)))
print('header: %s' % ('differs exactly in the value annotation' if head_ok else 'UNEXPECTED difference'))
for line in removed + added:
    print('   ' + line.rstrip('\n'))
sys.exit(0 if body_ok and head_ok else 1)
